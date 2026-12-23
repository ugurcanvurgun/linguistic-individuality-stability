"""Follow-up E (how different are people): invented data with a known structure."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import followup_e as fe  # noqa: E402
def _calls(n=400, k=4, between=1.0, within=1.0, seed=5):
    r = np.random.default_rng(seed)
    pid = np.repeat(np.arange(n), k)
    return pid, r.normal(0, between, n)[pid] + r.normal(0, within, n * k)
def test_ratio_and_alike_reference():
    pid, y = _calls(between=2.0, within=1.0)
    out = fe.ratio_with_reference(pid, y, 50, np.random.default_rng(1))
    assert out["people"] == 400 and out["calls"] == 1600
    assert out["ratio"] > out["ref_hi"]                       # people differ: above the everyone-alike range
    pid, y = _calls(between=0.0, within=1.0)
    out = fe.ratio_with_reference(pid, y, 50, np.random.default_rng(1))
    assert out["ref_lo"] <= out["ratio"] <= out["ref_hi"] + 0.05
def test_consistency_tracks_person_share():
    pid, y = _calls(between=1.0, within=1.0, k=5)
    c = fe.consistency(pid, y, 50, np.random.default_rng(2))
    assert 0.35 < c["r_mean"] < 0.65 and c["r_lo"] <= c["r_mean"] <= c["r_hi"]
    pid, y = _calls(between=0.0, within=1.0, k=5)
    assert abs(fe.consistency(pid, y, 50, np.random.default_rng(2))["r_mean"]) < 0.2
def test_people_with_one_call_and_missing_values_are_dropped():
    pid = np.array([0, 0, 1, 2, 2, 2])
    y = np.array([1.0, 2.0, 5.0, 3.0, np.nan, 4.0])
    inv, yy, cnt = fe._groups(pid, y)
    assert list(cnt) == [2, 2] and list(yy) == [1.0, 2.0, 3.0, 4.0]
def test_gap_pairs():
    pid = np.array([0, 0, 0, 1, 1, 2, 2, 2])
    day = np.array([0, 10, 100, 5, 70, 0, 3, 200], float)
    y = np.array([1, 2, 3, 4, 5, 6, 7, 8], float)
    g = fe.by_gap(pid, day, y)
    assert g["up_to_14_days"]["pairs"] == 2 and g["up_to_14_days"]["people"] == 2
    assert g["60_days_or_more"]["pairs"] == 3 and g["60_days_or_more"]["people"] == 3
