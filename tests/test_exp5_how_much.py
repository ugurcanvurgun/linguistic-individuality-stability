import sys
from pathlib import Path
import numpy as np
import polars as pl
import pytest
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import exp5_how_much as e5
VP, VS, VE250 = 1.0, 0.5, 2.0                 # person, conversation, 250-word window variances (invented); 500-word window variance = VE250 / 2
def synthetic(P=400, calls=8, nwin=11, seed=0):
    """Windows 3 minutes apart (tags 1.5, 4.5, ...): 250 words per 3 minutes = 83.3 own words per minute."""
    rng = np.random.default_rng(seed)
    rows = []
    for p in range(P):
        th = rng.normal(0, np.sqrt(VP))
        for j in range(calls):
            st = rng.normal(0, np.sqrt(VS))
            for k in range(nwin):
                rows.append(dict(person=f"P{p:04d}", conv=f"C{p:04d}_{j}", size=250, k=k, minute=3.0 * k + 1.5, i_rate=th + st + rng.normal(0, np.sqrt(VE250))))
    return pl.DataFrame(rows)
def exp1_row(feature="i_rate"):
    return dict(corpus="candor", subset="all", feature=feature, window_words="500", var_person=str(VP), var_conversation=str(VS), var_window=str(VE250 / 2))
def test_closed_form_reliability_for_known_variance_components():
    assert e5.reliability(1.0, 0.5, 0.5, 1, 500) == pytest.approx(1 / (1 + 0.5 + 0.5))
    assert e5.reliability(1.0, 0.5, 0.5, 2, 1000) == pytest.approx(1 / (1 + 0.25 + 0.125))
    assert e5.reliability(1.0, 0.0, 0.0, 3, 10) == pytest.approx(1.0)
    r = [e5.reliability(1.0, 0.5, 0.5, k, 1500) for k in range(1, 6)]
    assert all(b > a for a, b in zip(r, r[1:])) and e5.reliability(1, .5, .5, 3, 3000) > e5.reliability(1, .5, .5, 3, 500)
    assert e5.reliability(1.0, 0.5, 0.5, 10 ** 6, 10 ** 6) == pytest.approx(1.0, abs=1e-5)
def test_words_per_minute_is_measured_from_window_tags():
    assert e5.words_per_minute(synthetic(P=5, calls=3)) == pytest.approx(250 / 3.0)
def test_table_reliability_is_the_formula_with_minutes_times_measured_words(tmp_path):
    d = synthetic(P=30, calls=3, seed=1)
    import study_exps as se
    rows = e5.run(d, [exp1_row()], 20261210, tmp_path, ["i_rate"], minutes=[3, 12, 30], ks=[1, 3, 5], draws=3)
    wpm = 250 / 3.0
    feat = [r for r in rows if r["row_type"] == "feature"]
    assert len(feat) == 9 and {r["feature"] for r in feat} == {"i_rate"}
    for r in feat:
        assert r["words"] == pytest.approx(r["minutes"] * wpm)
        assert r["reliability"] == pytest.approx(e5.reliability(VP, VS, VE250 / 2, r["conversations"], r["minutes"] * wpm))
    med = [r for r in rows if r["row_type"] == "median_over_features"]
    assert len(med) == 9 and all(m["reliability"] == pytest.approx(next(r["reliability"] for r in feat if (r["minutes"], r["conversations"]) == (m["minutes"], m["conversations"]))) for m in med)
    cells, bad = se.check_numbers_only([tmp_path / "exp5_how_much.csv"])
    assert cells > 50 and bad == 0
def test_resampled_correlation_matches_the_prediction_when_the_model_is_true(tmp_path):
    d = synthetic(P=400, calls=8, seed=2)
    rows = e5.run(d, [exp1_row()], 20261210, tmp_path, ["i_rate"], minutes=[9, 21], ks=[1, 3], draws=20)
    feat = [r for r in rows if r["row_type"] == "feature"]
    assert len(feat) == 4
    for r in feat:
        assert r["people"] >= 300 and r["resampled_correlation"] == pytest.approx(r["predicted_correlation"], abs=0.06), r
    by = {(r["minutes"], r["conversations"]): r for r in feat}
    assert by[(21, 3)]["resampled_correlation"] > by[(9, 1)]["resampled_correlation"]
def test_resampling_is_seeded(tmp_path):
    d = synthetic(P=60, calls=4, seed=3)
    a = e5.run(d, [exp1_row()], 7, tmp_path, ["i_rate"], minutes=[9], ks=[2], draws=5)
    b = e5.run(d, [exp1_row()], 7, tmp_path, ["i_rate"], minutes=[9], ks=[2], draws=5)
    c = e5.run(d, [exp1_row()], 8, tmp_path, ["i_rate"], minutes=[9], ks=[2], draws=5)
    assert a[0]["resampled_correlation"] == b[0]["resampled_correlation"] != c[0]["resampled_correlation"]
def test_cells_with_too_few_people_are_left_empty(tmp_path):
    d = synthetic(P=10, calls=3, seed=4)
    rows = e5.run(d, [exp1_row()], 1, tmp_path, ["i_rate"], minutes=[9], ks=[1], draws=3)
    assert np.isnan(rows[0]["resampled_correlation"]) and np.isfinite(rows[0]["reliability"])
