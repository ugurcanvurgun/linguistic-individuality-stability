import sys
from pathlib import Path
import numpy as np
import polars as pl
import pytest
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import exp1_partner as xp
import study_exps as se
def small_layout(P=150, calls=5, nwin=4, seed=0):
    rng = np.random.default_rng(seed)
    person = np.repeat(np.arange(P), calls)
    partner = (person + rng.integers(1, P, person.size)) % P + 1000 * 0            # partners come from the same pool of people, never the person
    day = np.tile(np.arange(calls) * 9.0, P) + np.repeat(rng.integers(0, 30, P), calls)
    convn = np.tile(np.arange(1, calls + 1), P).astype(float)
    return person, partner, day, np.full(person.size, nwin), convn
def test_fit_recovers_planted_person_partner_conversation_and_noise_variances():
    lay = small_layout()
    rng = np.random.default_rng(5)
    res = [xp.fit_rows(*xp.simulate(rng, lay, 0.4, 0.2, 0.2, 0.3)) for _ in range(6)]
    for k, planted in (("vp", 0.4), ("vq", 0.2), ("vs", 0.2), ("ve", 0.3)):
        assert np.mean([r[k] for r in res]) == pytest.approx(planted, rel=0.25)
def test_zero_partner_variance_is_estimated_near_zero():
    lay = small_layout()
    rng = np.random.default_rng(6)
    res = [xp.fit_rows(*xp.simulate(rng, lay, 0.5, 0.0, 0.2, 0.3)) for _ in range(6)]
    assert np.mean([r["vq"] for r in res]) < 0.05
def test_bootstrap_resamples_people_with_whole_histories_and_keeps_partner_codes():
    lay = small_layout(P=60)
    rng = np.random.default_rng(7)
    args = xp.simulate(rng, lay, 0.4, 0.2, 0.2, 0.3)
    f = xp.fit_rows(*args)
    bs = xp.bootstrap(*args, B=8, rng=rng, start=f["theta"])
    assert len(bs) == 8 and all(np.isfinite(b["share_p"]) for b in bs)
    lo, hi = np.percentile([b["share_p"] for b in bs], [2.5, 97.5])
    assert lo <= f["share_p"] + 0.1 and hi >= f["share_p"] - 0.1
def test_exp1_task_for_strangers_adds_the_partner_part_and_nested_pilot_path_does_not():
    rng = np.random.default_rng(2)
    rows = []
    a, q = rng.normal(0, 1, 60), rng.normal(0, 0.8, 60)
    for p in range(60):
        for j in range(3):
            s = rng.normal(0, 0.5)
            partner = (p + j + 1) % 60
            for k in range(4):
                rows.append(dict(person=f"P{p:03d}", conv=f"C{p:03d}_{j}", partner=f"P{partner:03d}", day=7 * j + p % 3, size=500, k=k, pos=k + 1, minute=float(k),
                                 x=a[p] + q[partner] + s + rng.normal(0, 0.7), x__num=None, x__den=None))
    d = pl.DataFrame(rows)
    se._init({"candor": d}, se.Settings(exp1_bootstrap=6))
    row, err, _ = se.exp1_task(("candor", "all", "x", 500))
    assert err is None and row["partner_share"] > 0.1
    assert row["person_share"] + row["partner_share"] + row["conversation_share"] + row["window_share"] == pytest.approx(1.0, abs=1e-6)
    assert row["var_partner"] > 0.3
    se._init({"candor": d}, se.Settings.pilot_regression())
    row2, err2, _ = se.exp1_task(("candor", "all", "x", 500))
    assert err2 is None and "partner_share" not in row2
