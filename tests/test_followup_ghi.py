"""Follow-ups G, H, I (plan 12f to 12h): simulated data with a planted answer on tiny layouts; no main-cohort file is read."""
import sys
from pathlib import Path
import numpy as np
import polars as pl
import pytest
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "src" / "candor"))
sys.path.insert(0, str(ROOT / "tests"))
import exp2_minutes as e2
import followup_g as g
import followup_h as fh
import followup_i as fi
import study_exps as se
from test_exp2_minutes import layout
FEATS = ["i_rate", "you_rate", "um_ratio"]
def tiny_rows(ncalls, nwin=10, step=1.2, seed=0, gaps=False):
    """Person-calls of a tiny study: person p, call j, partner (p + j + 1) % P (the partner is in the table), one conversation per person-call."""
    r = np.random.default_rng(seed)
    P = len(ncalls)
    theta = r.normal(0, 1, P)
    rows = []
    for p in range(P):
        nw = nwin[p] if hasattr(nwin, "__len__") else nwin
        for j in range(ncalls[p]):
            q = (p + j + 1) % P
            for k in range(nw):
                v = theta[p] + r.normal(0, 0.7)
                rows.append(dict(person=f"P{p:02d}", conv=f"C{p:02d}_{j}", partner=f"P{q:02d}", day=j, size=250, k=k, pos=k + 1, minute=step * k + 0.6,
                                 i_rate=v + r.normal(0, 0.3), you_rate=v + r.normal(0, 0.5),
                                 um_ratio=(None if gaps and k == 3 and p % 2 == 0 else v + r.normal(0, 0.5))))
    return pl.DataFrame(rows)
@pytest.fixture
def table(tmp_path):
    d = tiny_rows([3] * 24)
    path = tmp_path / "t.parquet"
    d.write_parquet(path)
    return path
def spec_for(path, features, **over):
    return g.make_spec(0, features, path, minp=5, ref="i_rate", **over)
# ------------------------------------------------------------------------------------------------ G: one feature reproduces the single-feature bootstrap
def test_joint_with_one_feature_reproduces_analyze_full(table):
    M = g.load_master(table)
    R = g.Runner(M, spec_for(table, ["you_rate"]))
    d = M.filter(pl.col("you_rate").is_not_null())
    W, keep = se.build_w(d, "candor", 5, 10)
    y = se.zs(d["you_rate"].to_numpy().astype(float))[keep]
    K = 6
    main = e2.analyze_full(W, y, np.random.default_rng(11), n_shuffle=K, n_boot=K)
    assert np.allclose(R.feats[0].beta, main["beta"], atol=1e-9) and abs(R.feats[0].rise - main["rise"]) < 1e-9
    rng = np.random.default_rng(11)                    # same stream: K sets of shuffle keys, then K re-draws
    sb, sr = [], []
    for _ in range(K):
        b, r = R.feats[0].shuffled(rng.random(R.n_master))
        sb.append(b); sr.append(r)
    rb = []
    for _ in range(K):
        pick = rng.integers(0, R.n, R.n)
        b, r, failed = R.feats[0].redrawn(pick, e2.copy_number(pick, R.n))
        rb.append(r)
    assert np.allclose(np.mean(sb, axis=0), main["beta_shuffle"], atol=1e-9)
    assert g.p_up(np.array(sr), R.feats[0].rise, K) == pytest.approx(main["p_shuffle"])
    lo, hi = g.pct(np.array(rb))
    assert lo == pytest.approx(main["rise_lo"], abs=1e-9) and hi == pytest.approx(main["rise_hi"], abs=1e-9)
def test_two_features_share_one_draw_and_one_shuffle(table):
    M = g.load_master(table)
    R = g.Runner(M, spec_for(table, ["i_rate", "you_rate"]))
    rng = np.random.default_rng(5)
    beta, rise, fails = R.redraw_rep(rng)
    pick = np.random.default_rng(5).integers(0, R.n, R.n)
    cp = e2.copy_number(pick, R.n)
    for i, x in enumerate(R.feats):
        b, r, _ = x.redrawn(pick, cp)
        assert np.allclose(beta[i], b, equal_nan=True)
    keys = np.random.default_rng(6).random(R.n_master)
    sb, sr, _ = R.shuffle_rep(np.random.default_rng(6))
    for i, x in enumerate(R.feats):
        assert np.allclose(sb[i], x.shuffled(keys)[0])
    # same stretch order in both features: the shuffled values are the same permutation of each feature's values within a call (no gaps)
    a, b = R.feats
    assert np.array_equal(a.mi, b.mi)
def test_shuffle_rule_for_missing_stretches(table, tmp_path):
    d = tiny_rows([3] * 24, gaps=True)
    path = tmp_path / "gaps.parquet"
    d.write_parquet(path)
    M = g.load_master(path)
    R = g.Runner(M, spec_for(path, ["i_rate", "um_ratio"]))
    full, gap = R.feats
    assert gap.mi.size < full.mi.size and R.gap_calls[1] > 0 and R.gap_calls[0] == 0
    keys = np.random.default_rng(1).random(R.n_master)
    # within each call the stretches that have a value take the values in the order of the shared keys, and no missing stretch is filled
    kf = keys[gap.mi]
    for c in np.unique(gap.call)[:5]:
        s = np.where(gap.call == c)[0]
        perm = np.argsort(kf[s], kind="stable")
        ys = np.empty(gap.y.size)
        o = gap.order
        perm_all = np.lexsort((kf[o], gap.call[o]))
        ys[o] = gap.y[o][perm_all]
        assert np.allclose(np.sort(ys[s]), np.sort(gap.y[s]))
        assert np.allclose(ys[s], gap.y[s][perm])
# ------------------------------------------------------------------------------------------------ G: balanced panel and strata
def mixed_table(tmp_path):
    ncalls = [2] * 6 + [3] * 3 + [3] * 15 + [1]
    nwin = [10] * 6 + [7] * 3 + [10] * 15 + [10]          # persons 6 to 8 have no stretch in the last bin
    path = tmp_path / "mixed.parquet"
    tiny_rows(ncalls, nwin).write_parquet(path)
    return path
def test_strata_and_balanced_panel_filters(tmp_path):
    path = mixed_table(tmp_path)
    M = g.load_master(path)
    n = int(M["_pid"].max()) + 1
    assert n == 25
    two, three = g.version_mask(M, "calls2", "i_rate", 5), g.version_mask(M, "calls3p", "i_rate", 5)
    assert np.flatnonzero(two).tolist() == list(range(6)) and np.flatnonzero(three).tolist() == list(range(6, 24))
    assert not two[24] and not three[24]                  # the person with one call is in neither stratum
    bal = g.version_mask(M, "balanced", "i_rate", 5)
    assert np.flatnonzero(bal).tolist() == list(range(6)) + list(range(9, 24))     # not persons 6 to 8 (no last bin), not the one-call person
    R_all = g.Runner(M, spec_for(path, ["i_rate"]))
    R_two = g.Runner(M, spec_for(path, ["i_rate"], people="calls2"))
    R_bal = g.Runner(M, spec_for(path, ["i_rate"], people="balanced"))
    assert R_two.n == 6 and R_bal.n == 21 and R_all.n == 25
    a, t = R_all.feats[0], R_two.feats[0]
    # people are removed after the own pattern is computed: their own pattern is the one of the full table
    own_all = dict(zip(a.mi.tolist(), a.own.tolist()))
    assert all(own_all[m] == pytest.approx(o) for m, o in zip(t.mi.tolist(), t.own.tolist()))
    assert set(t.lp.tolist()) <= set(range(6)) and t.mi.size == 6 * 2 * 10
    assert all(x == 21 for x in [np.unique(R_bal.feats[0].lp).size])
def test_strata_are_complements_of_people_with_other_calls(tmp_path):
    path = mixed_table(tmp_path)
    M = g.load_master(path)
    two, three = g.version_mask(M, "calls2", "i_rate", 5), g.version_mask(M, "calls3p", "i_rate", 5)
    assert not (two & three).any()
    assert (two | three).sum() == 24
# ------------------------------------------------------------------------------------------------ G: quantities
def test_summarize_ratio_contrast_and_rise():
    beta = np.array([[0.5, 1.0, 1.0, 1.0]])
    point = (beta, np.full_like(beta, 0.1), np.array([0.5]))
    boot = (np.repeat(beta[None], 20, axis=0), np.full((20, 1), 0.5))
    sh = (np.repeat(np.array([[[0.9, 0.9, 0.9, 0.9]]]), 20, axis=0), np.full((20, 1), 0.0))
    rows = g.summarize(["i_rate"], point, sh, boot, {0.0: 0}, 1, 0)
    r = next(x for x in rows if x["row_type"] == "feature")
    assert r["ratio"] == pytest.approx(0.5) and r["contrast_C"] == pytest.approx(0.5) and r["C_hi_share_of_later"] == pytest.approx(0.5)
    assert r["C_p_shuffle"] == pytest.approx(1 / 21) and r["C_p_corrected"] == pytest.approx(16 / 21)
    assert not r["ratio_lo_at_least_0_90"] and r["rise"] == pytest.approx(0.5)
    assert g.p_up(np.array([0.1, 0.2, np.nan]), 0.15, 1000) == pytest.approx(2 / 1001)
# ------------------------------------------------------------------------------------------------ H
def test_split_first_bin_gives_twelve_bins_from_eleven():
    d = pl.DataFrame(dict(minute=[0.5, 1.4, 1.6, 2.9, 3.1, 5.9, 6.0, 32.9]))
    b = np.floor(g.split_first_bin(d)["minute"].to_numpy() / 3.0).astype(int)
    assert b.tolist() == [0, 0, 1, 1, 2, 2, 3, 11]
def test_first_turn_counts():
    main = pl.DataFrame(dict(person=["a", "b", "a"], minute=[1.0, 2.0, 4.0]))
    ft = pl.DataFrame(dict(person=["a", "b", "c", "a", "a"], minute=[0.5, 1.5, 2.0, 2.5, 4.0], first_turn_words=[250, 130, 10, 0, 0]))
    r = fh.first_turn_counts(main, ft, bins=(0, 1))
    assert r[0]["stretches_main"] == 2 and r[0]["stretches_first_turn_table"] == 4 and r[0]["stretches_added"] == 2
    assert r[0]["stretches_with_first_turn_words"] == 3 and r[0]["stretches_with_125_first_turn_words"] == 2
    assert r[0]["people_main"] == 2 and r[0]["people_first_turn_table"] == 3 and r[0]["people_in_both"] == 2
def test_first_turn_words_per_stretch_and_default_rows_unchanged():
    import build_windows as bw
    bw.init_worker()
    VOCAB = "we went out and then it was really good to see the people there so I think you know".split()
    text = lambda n, s=0: " ".join(VOCAB[(s + i) % len(VOCAB)] for i in range(n))
    own = [(text(300), 0.0, 100.0), (text(700, 3), 200.0, 900.0)]
    base = dict(key=("P1", "C1", "P2", 4), model="naturalturn", assent=sorted(bw.main_cfg()["assent_words"]), own_parts=own, channel=None)
    default, _ = bw.candor_task(base)
    kept, _ = bw.candor_task(dict(base, first_turn_own=True))
    other, _ = bw.candor_task(dict(base, first_turn_own=False))
    assert "first_turn_words" not in default[0]
    strip = lambda rows: [{k: v for k, v in r.items() if k != "first_turn_words"} for r in rows]
    assert strip(kept) == default and strip(other) == default                        # the option adds only the new column
    n_first = len(bw.ef.tag_parts(bw._nlp, own[:1]))
    ft = [r["first_turn_words"] for r in kept if r["size"] == 250]
    assert ft[0] == 250 and ft[1] == n_first - 250 and all(x == 0 for x in ft[2:])
    assert all(r["first_turn_words"] == 0 for r in other)
    assert bw.first_turn_words(300, 1, 250) == 50 and bw.first_turn_words(300, 2, 250) == 0
# ------------------------------------------------------------------------------------------------ I
def test_planted_constant_pattern_returns_one_without_noise_and_planted_slope_is_recovered():
    W = layout(P=40, calls=4, nwin=12, min_people=10)          # 6 bins, every call has the same two stretches per bin
    var = dict(var_person=1.0, var_partner=1e-6, var_conversation=1e-6, var_residual=1e-6, var_person_call=1e-6)
    z = fi.standard_draws(np.random.default_rng(3), W)
    est = fi.Estimator(W, {0: np.ones(W["person"].size, bool)})
    b = est.betas(fi.planted_values(W, z, var, np.ones(W["n_bins"])))[0][0]
    assert np.allclose(b, 1.0, atol=1e-3)                      # nothing attenuates the match: the planted constant pattern gives 1 in every bin
    a = np.array([1.0, 1.0, 1.0, 0.5, 0.5, 0.5])               # planted weights; the own pattern is the mean over all bins of the other calls (0.75 x person effect)
    b2, se2 = est.betas(fi.planted_values(W, z, var, a))[0]
    assert np.allclose(b2, a / a.mean(), atol=2e-3)
    rise, C = fi.rise_and_contrast(b, np.full_like(b, 0.01))
    assert abs(C) < 1e-3
def test_noise_in_the_pattern_attenuates_and_constant_expectation_is_flat():
    W = layout(P=60, calls=4, nwin=12, min_people=10)
    var = dict(var_person=0.3, var_partner=0.02, var_conversation=0.05, var_residual=0.65)
    est = fi.Estimator(W, {0: np.ones(W["person"].size, bool)})
    out = []
    for d in range(4):
        z = fi.standard_draws(np.random.default_rng(np.random.SeedSequence([1, d])), W)
        out.append(est.betas(fi.planted_values(W, z, var, np.ones(W["n_bins"])))[0][0])
    m = np.mean(out, axis=0)
    assert 0.3 < m.mean() < 0.95 and m.max() - m.min() < 0.3    # attenuated below 1, no time structure in the constant case
def test_draws_are_the_same_for_both_variance_versions_and_group_masks():
    W = layout(P=10, calls=3, nwin=6, min_people=3)
    z1 = fi.standard_draws(np.random.default_rng(np.random.SeedSequence([20270101, 73, 0, 0])), W)
    z2 = fi.standard_draws(np.random.default_rng(np.random.SeedSequence([20270101, 73, 0, 0])), W)
    assert all(np.array_equal(z1[k], z2[k]) for k in z1)
    m = fi.group_masks(np.array([1, 2, 2, 3, 5]))
    assert m[0].all() and m[2].tolist() == [False, True, True, False, False] and m[3].tolist() == [False, False, False, True, True]
def test_numbers_only_check_on_a_g_table(tmp_path):
    rows = [dict(version=0, row_type="feature", name="i_rate", curve="self_match", bin=0, minute_start=0.0, coefficient=0.5, lo=0.1, hi=0.9, flag=True),
            dict(version=0, row_type="mean_over_features", name="all", curve="shuffled_order", bin=1, minute_start=3.0, coefficient=float("nan"), lo=float("nan"), hi=float("nan"), flag=False)]
    p = tmp_path / "t.csv"
    g.write_csv(p, rows)
    assert se.check_numbers_only([p]) == (20, 0)
