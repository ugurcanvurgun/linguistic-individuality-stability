"""Follow-up S (plan 15f/15g): planted first-stretch shortfall, decision rules, seeds, checkpoints. Invented data only."""
import sys
from pathlib import Path
import numpy as np
import pytest
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import followup_s as fs  # noqa: E402
def test_weights_are_first_stretch_only():
    a = fs.weights(11, 0.2)
    assert np.isclose(a[0], 0.8) and np.allclose(a[1:], 1)
    assert np.allclose(fs.weights(11, 0.0), 1)
def test_seeds_depend_only_on_setting_dataset_role():
    x = fs.rng_for(1, 5, 7).random(3)
    assert np.allclose(x, fs.rng_for(1, 5, 7).random(3))
    assert not np.allclose(x, fs.rng_for(1, 5, 8).random(3))
    assert not np.allclose(x, fs.rng_for(2, 5, 7).random(3))
def _curves(first, later, n, sd, rng):
    base = np.array([first] + [later] * 10)
    return base + rng.normal(0, sd, (n, 11))
def test_decision_rule_fires_without_shortfall_and_not_with_planted_one():
    r = np.random.default_rng(0)
    pt = np.array([1.0] + [1.0] * 10)
    sh = _curves(0.0, 0.0, 200, 0.05, r)
    res = fs.decide(pt, sh, _curves(1.0, 1.0, 1000, 0.02, r))
    assert res["rule_090"] and not res["C_lo_above_0"] and not res["buildup_both"]
    pt2 = np.array([0.8] + [1.0] * 10)
    res2 = fs.decide(pt2, sh, _curves(0.8, 1.0, 1000, 0.02, r))
    assert not res2["rule_090"] and res2["C_lo_above_0"] and res2["buildup_both"] and res2["C_p_shuffle"] == pytest.approx(1 / 201)
def test_undefined_ratio_does_not_meet_the_rule():
    r = np.random.default_rng(1)
    pt = np.full(11, 0.05)
    res = fs.decide(pt, _curves(0, 0, 200, 0.05, r), _curves(0.05, 0.05, 1000, 0.01, r))
    assert not res["ratio_defined"] and not res["rule_090"]
def test_failed_redraws_are_ignored_not_counted_as_values():
    r = np.random.default_rng(2)
    boot = _curves(1.0, 1.0, 1000, 0.02, r)
    boot[:100] = np.nan
    res = fs.decide(np.ones(11), _curves(0, 0, 200, 0.05, r), boot)
    assert res["boot_valid"] == 900 and res["rule_090"]
def test_summary_and_validation():
    sub = [dict(rule_090=i < 150, C_lo_above_0=i < 20, buildup_both=i < 10, ratio_defined=True, ratio=1.0, ratio_lo=0.9, contrast_C=0.0, C_lo=-0.1,
                C_p_shuffle=0.5, rise_lo_above_0=i < 2, rise_detected=i < 1, failed_redraw_fits=0, seconds=1.0) for i in range(200)]
    row = fs.summarize_setting(sub, 0.0)
    assert row["rule_090_excludes_buildup_over_10pct_share"] == 0.75 and row["both_buildup_criteria_n"] == 10 and row["datasets"] == 200
    assert fs.validate_d0(row)["passed"]
    row["rise_interval_above_0_share"] = 0.2
    assert not fs.validate_d0(row)["passed"]
def test_checkpoint_resume_skips_finished_datasets(tmp_path, monkeypatch):
    monkeypatch.setattr(fs, "run_task", lambda t: dict(setting=t[0], dataset=t[1]))
    fs.run_task_ckpt((0, 3, 1, 1, tmp_path))
    assert fs.ckpt(tmp_path, 0, 3).exists() and not list(tmp_path.glob("*.tmp"))
    todo = list(fs.pending_tasks(5, 1, 1, tmp_path, fs.swap_used_gb(), lambda *a: None))
    assert (0, 3, 1, 1, tmp_path) not in todo and len(todo) == 5 * 4 - 1
@pytest.mark.skipif(not (ROOT / "data/derived/layout_candor_main.parquet").exists(), reason="layout file absent")
def test_planted_answer_on_the_real_layout():
    import exp2_minutes as e2
    W = e2.load_windows()
    got = {}
    for d in (0.0, 0.2):
        got[d] = np.mean([fs.analyze_s(W, fs.simulate_s(fs.rng_for(0, k, 0), W, d), 0, k, 2, 2)["ratio"] for k in range(2)])
    assert abs(got[0.0] - 1.0) < 0.1 and abs(got[0.2] - 0.8) < 0.1
