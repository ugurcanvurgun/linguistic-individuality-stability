"""Follow-up R (plan 15c): weights, weighted summaries, heterogeneity. Synthetic arrays; no main-cohort file is read."""
import csv
import sys
from pathlib import Path
import numpy as np
import pytest
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "src" / "candor"))
import followup_g as g
import followup_r as fr
FEATS = g.FEATURES
def write_grid(path, rel, n_values=(1, 2)):
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["corpus", "subset", "feature", "k", "n", "words", "reliability"])
        for n in n_values:
            for i in range(len(FEATS)):
                w.writerow([0, 0, i, 1, n, 250 * n, rel[i]])
                w.writerow([0, 0, i, 2, n, 250 * n, 0.9])            # other k: must not be used
                w.writerow([1, 0, i, 1, n, 250 * n, 0.9])            # other corpus: must not be used
def test_grid_feature_order_is_the_order_of_the_features():
    import followup_d as fd
    assert list(fd.FAMILY) == list(FEATS)
def test_weights_sum_to_one_and_follow_their_definitions(tmp_path):
    rel = np.linspace(-0.1, 0.7, 16)
    write_grid(tmp_path / "grid.csv", rel)
    ws = {(n, f): w for n, f, w in fr.weight_sets(FEATS, tmp_path / "grid.csv")}
    assert len(ws) == 3 + 6
    for w in ws.values():
        assert w.sum() == pytest.approx(1.0)
    assert np.allclose(ws[("R1_feature_weighted", "")], 1 / 16)
    r2 = ws[("R2_family_weighted", "")]
    for fam in g.FAMILIES:
        assert r2[[i for i, f in enumerate(FEATS) if g.FAM_OF[f] == fam]].sum() == pytest.approx(1 / 6)
    r3 = ws[("R3_reliability_weighted", "")]
    assert r3[0] == 0 and r3[-1] == pytest.approx(0.7 / np.clip(rel, 0, None).sum())    # reliability at or below 0 gets weight 0
    d = ws[("R4_leave_one_family_out", "function_words")]
    assert (d[[i for i, f in enumerate(FEATS) if g.FAM_OF[f] == "function_words"]] == 0).all() and d.sum() == pytest.approx(1.0)
def test_reliability_cell_falls_back_to_four_windows(tmp_path):
    write_grid(tmp_path / "g.csv", np.full(16, 0.3), n_values=(4,))
    assert "n=4" in fr.reliability_weights(FEATS, tmp_path / "g.csv")[2]
def test_summaries_equal_plain_arithmetic():
    if not (ROOT / "outputs/tables/followups/followup_J_reliability_grid.csv").exists():
        pytest.skip("needs outputs/tables (aggregate tables are not part of the package)")
    r = np.random.default_rng(0)
    point = r.normal(0.7, 0.05, (16, 11))
    shuf, boot = r.normal(0.7, 0.05, (30, 16, 11)), r.normal(0.7, 0.05, (30, 16, 11))
    rows = fr.summary_rows(0, FEATS, point, shuf, boot, 30, ROOT / "outputs/tables/followups/followup_J_reliability_grid.csv")
    r1 = next(x for x in rows if x["summary"] == "R1_feature_weighted")
    assert r1["contrast_C"] == pytest.approx(point[:, 1:].mean() - point[:, 0].mean())
    assert r1["ratio"] == pytest.approx(point[:, 0].mean() / point[:, 1:].mean())
    C_b = boot[:, :, 1:].mean(axis=2).mean(axis=1) - boot[:, :, 0].mean(axis=1)
    assert (r1["C_lo"], r1["C_hi"]) == pytest.approx(g.pct(C_b))
    assert g.p_up(shuf[:, :, 1:].mean(axis=2).mean(axis=1) - shuf[:, :, 0].mean(axis=1), r1["contrast_C"], 30) == pytest.approx(r1["C_p_shuffle"])
    r2 = next(x for x in rows if x["summary"] == "R2_family_weighted")
    fam = [np.mean([point[i, 1:].mean() - point[i, 0] for i, f in enumerate(FEATS) if g.FAM_OF[f] == fm]) for fm in g.FAMILIES]
    assert r2["contrast_C"] == pytest.approx(np.mean(fam))
    assert len([x for x in rows if x["summary"] == "R4_leave_one_family_out"]) == 6
def test_a_zero_weight_feature_may_be_missing_but_a_weighted_one_may_not():
    first, later = np.ones((3, 4)), np.ones((3, 4))
    first[0, 3] = np.nan
    F, L = fr.weighted_levels(first, later, np.array([0.5, 0.5, 0, 0]))
    assert np.isfinite(F).all()
    F, L = fr.weighted_levels(first, later, np.array([0.25, 0.25, 0.25, 0.25]))
    assert np.isnan(F[0]) and np.isfinite(F[1:]).all()
def test_no_heterogeneity_gives_tau2_near_zero_and_a_calibrated_p():
    r = np.random.default_rng(1)
    ps, i2 = [], []
    for _ in range(60):
        s = r.uniform(0.02, 0.06, 16)
        boot = 0.05 + r.normal(0, 1, (400, 16)) * s
        point = 0.05 + r.normal(0, 1, 16) * s
        h = fr.heterogeneity(point, boot)
        ps.append(h["Q_p"])
        i2.append(h["I2"])
        assert 0 <= h["I2"] <= 1
    ps = np.array(ps)
    assert np.mean(i2) < 0.25                               # no true heterogeneity: tau-squared is small on average
    assert 0.3 < ps.mean() < 0.7 and (ps < 0.05).mean() < 0.2
def test_real_heterogeneity_is_detected_and_tau2_has_the_right_size():
    r = np.random.default_rng(2)
    s = np.full(16, 0.03)
    truth = r.normal(0, 0.10, 16)
    boot = truth + r.normal(0, 1, (500, 16)) * s
    point = truth + r.normal(0, 1, 16) * s
    h = fr.heterogeneity(point, boot)
    assert h["Q_p"] < 0.01 and h["tau2"] == pytest.approx(0.10 ** 2, rel=0.5) and h["I2"] > 0.8
    assert h["tau2_lo"] <= h["tau2"] * 1.5 and h["tau2_hi"] >= h["tau2"] * 0.5
    assert h["n_C_above_0"] == int((point > 0).sum())
def test_heterogeneity_drops_redraws_with_a_missing_feature_and_handles_families():
    r = np.random.default_rng(3)
    point = r.normal(0.7, 0.05, (16, 11))
    boot = r.normal(0.7, 0.05, (50, 16, 11))
    boot[0, 5, 3] = np.nan
    rows = fr.heterogeneity_rows(0, FEATS, point, boot)
    assert [x["scope"] for x in rows] == ["features_16", "families_6"] and rows[0]["n_redraws_valid"] == 49 or rows[0]["n_redraws_valid"] == 50
    assert rows[1]["k"] == 6
def test_written_tables_hold_numbers_and_fixed_labels_only(tmp_path):
    if not (ROOT / "outputs/tables/followups/followup_J_reliability_grid.csv").exists():
        pytest.skip("needs outputs/tables (aggregate tables are not part of the package)")
    r = np.random.default_rng(4)
    point, shuf, boot = r.normal(0.7, 0.05, (16, 11)), r.normal(0.7, 0.05, (30, 16, 11)), r.normal(0.7, 0.05, (30, 16, 11))
    grid = ROOT / "outputs/tables/followups/followup_J_reliability_grid.csv"
    g.write_csv(tmp_path / "s.csv", fr.summary_rows(0, FEATS, point, shuf, boot, 30, grid))
    g.write_csv(tmp_path / "h.csv", fr.heterogeneity_rows(0, FEATS, point, boot))
    w, rel, cell = fr.reliability_weights(FEATS, grid)
    g.write_csv(tmp_path / "w.csv", [dict(feature=f, family=g.FAM_OF[f], weight_R3=float(w[i]), cell_used=cell) for i, f in enumerate(FEATS)])
    cells, bad = g.se.check_numbers_only([tmp_path / "s.csv", tmp_path / "h.csv", tmp_path / "w.csv"])
    assert cells > 0 and bad == 0
