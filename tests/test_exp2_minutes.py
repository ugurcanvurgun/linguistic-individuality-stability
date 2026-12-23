import sys
from pathlib import Path
import numpy as np
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import exp2_minutes as e


def layout(P=150, calls=4, nwin=12, step=1.5, min_people=50):
    person, call, conv, partner, pin, minute = [], [], [], [], [], []
    cid = 0
    for p in range(P):
        for j in range(calls):
            q = (p + j + 1) % P
            for k in range(nwin):
                person.append(p); call.append(cid); conv.append(min(p, q) * P + max(p, q)); partner.append(q); pin.append(True)
                minute.append(step * k + 0.5)
            cid += 1
    return e.make_windows(person, call, conv, partner, pin, minute, min_people)


def test_bins_and_minute_tags():
    W = layout()
    assert W["n_bins"] == 6 and W["bin"].max() == 5 and W["minute"].min() == 0.5
    W2 = layout(min_people=200)                                   # more people required than exist -> no bins
    assert W2["n_bins"] == 0


def test_leave_one_call_out_never_includes_current_call():
    W = layout(P=20, min_people=5)
    y = W["call"].astype(float)                                   # every call has its own constant value
    own = e.patterns(W, y)[0]
    for c in (0, 5, 17):
        s = W["call"] == c
        others = np.unique(W["call"][(W["person"] == W["person"][s][0]) & ~s])
        assert np.allclose(own[s], others.mean())
        assert c not in others


def test_partner_pattern_excludes_shared_conversation():
    W = layout(P=20, min_people=5)
    y = W["call"].astype(float)
    z = e.partner_pattern(W, y)
    c = 3
    s = W["call"] == c
    q_orig = W["partner"][s][0]
    q = int(np.where(W["person_orig"] == q_orig)[0][0])
    conv = W["conv"][s][0]
    qcalls = np.unique(W["call"][W["person"] == q])
    shared = np.unique(W["call"][(W["person"] == q) & (W["conv"] == conv)])
    expect = np.mean([x for x in qcalls if x not in shared])
    assert np.allclose(z[s], expect)


def test_shuffle_keeps_counts_and_call_means_and_tags():
    W = layout(P=30, min_people=5)
    y = np.random.default_rng(0).normal(size=W["person"].size)
    ys = e.shuffle_within_calls(W, y, np.random.default_rng(1))
    assert np.allclose(np.bincount(W["call"], y), np.bincount(W["call"], ys))
    assert not np.allclose(y, ys)
    assert np.array_equal(np.sort(y), np.sort(ys))


def test_fast_curve_matches_ols_with_clustered_se():
    import statsmodels.api as sm
    W = layout(P=60, min_people=10)
    y = e.simulate_values(np.random.default_rng(3), W, True)
    own = e.patterns(W, y)[0]
    ok = np.isfinite(own)
    Wk = {k: (v[ok] if isinstance(v, np.ndarray) and v.ndim == 1 and v.size == ok.size else v) for k, v in W.items()}
    beta, se = e.curve(e.person_bin_stats(Wk, [own[ok], y[ok]]))
    b = 2
    s = Wk["bin"] == b
    r = sm.OLS(y[ok][s], sm.add_constant(own[ok][s])).fit(cov_type="cluster", cov_kwds={"groups": Wk["person"][s]}, use_correction=True)
    assert beta[b, 1] == pytest.approx(r.params[1], rel=1e-6)
    assert se[b, 1] == pytest.approx(r.bse[1], rel=0.02)         # small-sample factor conventions differ slightly


def test_bootstrap_weights_equal_replicating_people():
    W = layout(P=40, min_people=5)
    y = e.simulate_values(np.random.default_rng(5), W, False)
    st = e.person_bin_stats(W, [e.patterns(W, np.nan_to_num(y))[0], y])
    m = np.zeros(W["n_people"])
    m[3], m[7] = 2, 1
    b1, _ = e.curve(st, m)
    both = np.concatenate([st[3:4], st[3:4], st[7:8]])
    b2, _ = e.curve(both)
    assert np.allclose(b1, b2)


def test_planted_rise_is_recovered_and_absent_rise_is_flat():
    W = layout(P=300, nwin=18, step=1.0, min_people=50)
    rng = np.random.default_rng(11)
    up = e.analyze(W, e.simulate_values(rng, W, True, plant_bin=2), rng, 100, 100)
    assert up["detected"] and abs(up["plateau"] - 2) <= 1
    flat = e.analyze(W, e.simulate_values(rng, W, False), rng, 100, 100)
    assert not flat["detected"]


def test_deterministic_rerun():
    W = layout(P=60, min_people=10)
    y = e.simulate_values(np.random.default_rng(2), W, True)
    a = e.analyze(W, y, np.random.default_rng(7), 20, 20)
    b = e.analyze(W, y, np.random.default_rng(7), 20, 20)
    assert a["rise_lo"] == b["rise_lo"] and a["p_shuffle"] == b["p_shuffle"] and np.array_equal(a["beta"], b["beta"])


def test_convergence_curve_recovers_planted_partner_effect():
    W = layout(P=200, nwin=10, step=1.5, min_people=50)
    rng = np.random.default_rng(4)
    theta = rng.normal(size=W["n_people"])
    q = np.searchsorted(W["person_orig"], W["partner"])
    y = theta[W["person"]] + 0.5 * theta[q] + rng.normal(0, 0.5, W["person"].size)
    r = e.analyze(W, y, rng, 5, 5, partner=True)
    assert r["beta_partner"].mean() > 0.2


def test_full_mixed_model_agrees_with_fast_on_small_data():
    W = layout(P=40, nwin=12, step=1.5, min_people=10)
    y = e.simulate_values(np.random.default_rng(8), W, False)
    bf, sf = e.full_curve(W, y)
    own = e.patterns(W, y)[0]
    ok = np.isfinite(own)
    Wk = {k: (v[ok] if isinstance(v, np.ndarray) and v.ndim == 1 and v.size == ok.size else v) for k, v in W.items()}
    b, s = e.curve(e.person_bin_stats(Wk, [own[ok], y[ok]]))
    assert np.nanmean(np.abs(bf - b[:, 1])) < 0.15


def test_full_analysis_detects_planted_rise_and_is_seeded():
    W = layout(P=200, nwin=18, step=1.0, min_people=50)
    y = e.simulate_values(np.random.default_rng(12), W, True, plant_bin=2)
    a = e.analyze_full(W, y, np.random.default_rng(3), 10, 10)
    b = e.analyze_full(W, y, np.random.default_rng(3), 10, 10)
    assert a["detected"] or a["p_shuffle"] == pytest.approx(1 / 11)     # with 10 shuffles the smallest p is 1/11 > 0.05
    assert a["rise_lo"] > 0 and abs(a["plateau"] - 2) <= 1
    assert a["rise_lo"] == b["rise_lo"] and a["p_shuffle"] == b["p_shuffle"]


def test_max_bin_caps_the_range():
    person = np.repeat(np.arange(60), 10)
    minute = np.tile(np.arange(10) * 3.0 + 1, 60)
    W = e.make_windows(person, person, person, person + 1000, np.zeros(600, bool), minute, 50, max_bin=4)
    assert W["n_bins"] == 5 and W["bin"].max() == 4 and W["minute"].max() < 15
def _partner_sim(W, rng, partner_weight):
    """Own pattern weight 1 in every bin; weight on the partner's trait per bin = partner_weight(bin)."""
    theta = rng.normal(size=W["n_people"])
    q = np.searchsorted(W["person_orig"], W["partner"])
    c = np.asarray(partner_weight(np.arange(W["n_bins"])))[W["bin"]]
    return theta[W["person"]] + c * theta[q] + rng.normal(0, 0.5, W["person"].size) + rng.normal(0, 0.3, W["n_calls"])[W["call"]]
def test_partner_term_recovers_planted_partner_rise_with_interval_and_plateau():
    W = layout(P=200, nwin=12, step=1.5, min_people=50)
    rng = np.random.default_rng(21)
    y = _partner_sim(W, rng, lambda b: np.minimum(0.6, 0.3 * b))
    r = e.analyze_full(W, y, np.random.default_rng(5), 10, 30, partner_term=True)
    assert r["beta_partner"].shape == (W["n_bins"],) and r["beta"].shape == (W["n_bins"],)
    assert r["rise_partner"] > 0.2 and r["rise_partner_lo"] > 0 and r["rise_partner_hi"] >= r["rise_partner"]
    assert abs(r["plateau_partner"] - 2) <= 1
    assert 0 < r["p_shuffle_partner"] <= 1
def test_partner_term_flat_when_partner_weight_is_constant():
    W = layout(P=200, nwin=12, step=1.5, min_people=50)
    y = _partner_sim(W, np.random.default_rng(22), lambda b: 0.3 + 0 * b)
    r = e.analyze_full(W, y, np.random.default_rng(6), 10, 30, partner_term=True)
    assert abs(r["rise_partner"]) < 0.25 and r["rise_partner_lo"] < 0 < r["rise_partner_hi"]
def test_partner_term_does_not_change_the_random_stream():
    W = layout(P=60, nwin=12, step=1.5, min_people=10)
    y = _partner_sim(W, np.random.default_rng(23), lambda b: 0.2 + 0 * b)
    a = e.analyze_full(W, y, np.random.default_rng(9), 4, 4)
    r1 = np.random.default_rng(9)
    e.analyze_full(W, y, r1, 4, 4, partner_term=True)
    r2 = np.random.default_rng(9)
    e.analyze_full(W, y, r2, 4, 4)
    assert r1.random() == r2.random() and np.isfinite(a["rise"])
