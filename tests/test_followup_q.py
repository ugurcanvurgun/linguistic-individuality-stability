"""Follow-up Q (plan 15b): held-out gain, folds, replicates. Simulated tiny layouts; no main-cohort file is read."""
import sys
from pathlib import Path
import numpy as np
import pytest
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "src" / "candor"))
sys.path.insert(0, str(ROOT / "tests"))
import followup_g as g
import followup_q as fq
from test_followup_ghi import tiny_rows
def brute_gain(x, y, w, fold, k=10):
    """Gain by explicit least squares on rows repeated by their weights, one fold at a time."""
    sse1 = sse0 = 0.0
    for j in range(k):
        te, tr = fold == j, fold != j
        rep = lambda a, m: np.repeat(a[m], w[m].astype(int))
        X = np.column_stack([np.ones(rep(x, tr).size), rep(x, tr)])
        beta = np.linalg.lstsq(X, rep(y, tr), rcond=None)[0]
        yt, xt, wt = y[te], x[te], w[te]
        sse1 += (wt * (yt - beta[0] - beta[1] * xt) ** 2).sum()
        sse0 += (wt * (yt - rep(y, tr).mean()) ** 2).sum()
    return 1 - sse1 / sse0
def test_pooled_gain_equals_explicit_least_squares_with_weights():
    r = np.random.default_rng(1)
    n = 300
    x = r.normal(size=n)
    y = 0.6 * x + r.normal(size=n)
    w = r.integers(0, 3, n).astype(float)
    fold = r.integers(0, 10, n)
    assert fq.pooled_gain(x, y, w, fold) == pytest.approx(brute_gain(x, y, w, fold), abs=1e-10)
def test_gain_is_positive_for_signal_and_not_positive_for_noise():
    r = np.random.default_rng(2)
    n = 4000
    x = r.normal(size=n)
    fold = r.integers(0, 10, n)
    assert fq.pooled_gain(x, 0.7 * x + r.normal(size=n), np.ones(n), fold) > 0.2
    assert fq.pooled_gain(x, r.normal(size=n), np.ones(n), fold) < 0.005
def test_gain_can_be_negative_and_is_nan_when_a_training_set_is_too_small():
    r = np.random.default_rng(3)
    x, y = r.normal(size=12), r.normal(size=12)
    fold = np.arange(12) % 10
    assert fq.pooled_gain(x, y, np.ones(12), fold) < 0
    assert np.isnan(fq.pooled_gain(x[:3], y[:3], np.ones(3), np.array([0, 1, 2])))
def test_folds_are_balanced_and_deterministic():
    f1 = fq.fold_assign(np.random.default_rng(5), 688)
    assert np.array_equal(f1, fq.fold_assign(np.random.default_rng(5), 688))
    assert np.bincount(f1).min() >= 68 and np.bincount(f1).max() <= 69
@pytest.fixture
def table(tmp_path):
    d = tiny_rows([3] * 40, nwin=10)
    path = tmp_path / "t.parquet"
    d.write_parquet(path)
    return path
def runner(table, feats=("i_rate", "you_rate")):
    return fq.QRunner(g.load_master(table), feats, minp=5)
def test_a_person_stays_in_one_fold_and_copies_share_it(table):
    R = runner(table)
    fold = fq.fold_assign(np.random.default_rng(0), R.n)
    x = R.feats[0]
    pf = np.full(R.n, -1)
    pf[x.lp] = fold[x.lp]
    assert (fold[x.lp] == pf[x.lp]).all()
    # re-draw: weights are copies of the same person, so the gain equals the gain of the explicitly repeated rows
    pick = np.random.default_rng(1).integers(0, R.n, R.n)
    w = np.bincount(pick, minlength=R.n).astype(float)
    r0 = x.rows[0]
    got = fq.pooled_gain(x.x[r0], x.y[r0], w[x.lp[r0]], fold[x.lp[r0]])
    assert got == pytest.approx(brute_gain(x.x[r0], x.y[r0], w[x.lp[r0]], fold[x.lp[r0]]), abs=1e-10)
def test_replicates_are_reproducible_and_shuffle_keeps_own_pattern(table):
    R = runner(table)
    a, b = R.redraw_rep(np.random.default_rng(7)), R.redraw_rep(np.random.default_rng(7))
    assert np.array_equal(a, b, equal_nan=True) and a.shape == (2, R.B)
    s = R.shuffle_rep(np.random.default_rng(8))
    x = R.feats[0]
    ys = x.shuffled_y(np.random.default_rng(8).random(R.n_master))
    assert np.allclose(np.sort(ys), np.sort(x.y))                      # a permutation of the same values
    for c in np.unique(x.call)[:5]:                                     # values stay inside their call
        assert np.allclose(np.sort(ys[x.call == c]), np.sort(x.y[x.call == c]))
    assert s.shape == (2, R.B)
def test_tables_have_one_row_per_definition_and_bin(table):
    R = runner(table)
    point = R.point()
    sh, bt = R.replicates(1, 6, lambda *_: None), R.replicates(2, 6, lambda *_: None)
    series, contrast = fq.row_stats(R.features, point, sh, bt, 6)
    nrows = 1 + len({g.FAM_OF[f] for f in R.features}) + len(R.features)
    assert len(contrast) == nrows and len(series) == nrows * R.B * 2
    top = contrast[0]
    assert top["contrast_C"] == pytest.approx(point[:, 1:].mean(axis=1).mean() - point[:, 0].mean()) and top["row_type"] == "mean_over_features"
    assert 0 < top["C_p_shuffle"] <= 1 and top["gain_first"] == pytest.approx(point[:, 0].mean())
def test_written_tables_hold_numbers_and_fixed_labels_only(table, tmp_path):
    R = runner(table)
    series, contrast = fq.row_stats(R.features, R.point(), R.replicates(1, 4, lambda *_: None), R.replicates(2, 4, lambda *_: None), 4)
    g.write_csv(tmp_path / "s.csv", series)
    g.write_csv(tmp_path / "c.csv", contrast)
    cells, bad = g.se.check_numbers_only([tmp_path / "s.csv", tmp_path / "c.csv"])
    assert cells > 0 and bad == 0
