"""Follow-up P (plan 15a): stretch position as the bin, the clock-bin path equals follow-up G, the bin-0 description. Simulated tiny layouts; no main-cohort file is read."""
import sys
from pathlib import Path
import numpy as np
import polars as pl
import pytest
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "src" / "candor"))
sys.path.insert(0, str(ROOT / "tests"))
import followup_g as g
import followup_p as fp
from test_followup_ghi import tiny_rows
FEATS = ["i_rate", "you_rate"]
@pytest.fixture
def table(tmp_path):
    d = tiny_rows([3] * 24, nwin=10)
    d = d.with_columns(pl.col("i_rate").alias("speech_rate"), (pl.col("k") * 0 + 250).alias("speech_rate__num"), (pl.col("k") * 0.0 + 1.5).alias("speech_rate__den"))
    path = tmp_path / "t.parquet"
    d.write_parquet(path)
    return path
def spec(path, vkey=0, binning="position", **over):
    return fp.make_spec(vkey, FEATS, path, binning=binning, minp=5, **over)
def test_position_is_the_bin_and_later_positions_are_dropped(table):
    M = g.load_master(table)
    P = fp.position_prep(M, "i_rate", 5, 10, 6)
    pos = P["d"]["pos"].to_numpy()[P["keep"]]
    assert P["W"]["n_bins"] == 6
    assert np.array_equal(P["W"]["bin"][pos <= 6], pos[pos <= 6] - 1)
    assert (P["W"]["bin"][pos > 6] == -1).all() and not P["ok"][pos > 6].any()
    own_clock = g._prep(M, "i_rate", 5, 10)["own"]
    assert np.allclose(P["own"], own_clock, equal_nan=True)            # own pattern uses all stretches kept by G, as the plan says
def test_clock_path_equals_followup_g(table):
    Rc = fp.PRunner(g.load_master(table), spec(table, binning="clock"))
    Rg = g.Runner(g.load_master(table), g.make_spec(0, FEATS, table, minp=5))
    assert np.allclose(Rc.point()[0], Rg.point()[0], atol=1e-10) and Rc.B == Rg.B
def test_position_runner_uses_positions_only(table):
    R = fp.PRunner(g.load_master(table), spec(table))
    assert R.B == 6 and all(x.W["bin"].max() == 5 for x in R.feats)
    keys = np.random.default_rng(3).random(R.n_master)
    b1, r1, _ = R.shuffle_rep(np.random.default_rng(3))
    assert np.allclose(b1[0], R.feats[0].shuffled(keys)[0])
    pick = np.random.default_rng(4).integers(0, R.n, R.n)
    beta, rise, fails = R.redraw_rep(np.random.default_rng(4))
    b, _, _ = R.feats[0].redrawn(pick, g.e2.copy_number(pick, R.n))
    assert np.allclose(beta[0], b, equal_nan=True)
def test_shuffle_permutes_only_within_the_positions_used(table):
    R = fp.PRunner(g.load_master(table), spec(table))
    x = R.feats[0]
    assert (x.W["bin"] >= 0).all() and x.W["bin"].max() <= 5                 # rows at positions 7 and later are not in the table the shuffle works on
    assert x.rows[0].size == x.rows[5].size                                   # one stretch per person-call at each position in this layout
def test_balanced_version_needs_every_position(tmp_path):
    d = tiny_rows([3] * 24, nwin=[10] * 20 + [4] * 4)                         # last four people have only positions 1 to 4
    path = tmp_path / "b.parquet"
    d.write_parquet(path)
    M = g.load_master(path)
    R = fp.PRunner(M, fp.make_spec(1, FEATS, path, minp=5))
    assert R.n == 20 and R.mask.sum() == 20 and not R.mask[20:].any()
    assert R.B == 6
def test_summary_tables_have_position_columns(table, tmp_path):
    s = spec(table)
    fp.compute([(s, 4, 4)], tmp_path / "w", 1, 1, lambda *_: None, chunk=2)
    R, point, sh, bt, rr, sr, cr_ = fp.version_tables(s, 4, 4, tmp_path / "w")
    assert rr[0]["first_position"] == 1 and rr[0]["later_positions"] == "2 to 6" and not any(k.startswith("rise") for k in rr[0])
    assert {r["position"] for r in sr} == {1, 2, 3, 4, 5, 6} and len(cr_) == 2 * 6
    assert rr[0]["contrast_C"] == pytest.approx(point[0][:, 1:].mean() - point[0][:, 0].mean())
def test_bin0_description_groups_and_differences(table):
    M = g.load_master(table)
    T = fp.person_table(M, FEATS, minp=5)
    assert T["n"] == 24 and T["stretches"].sum() == 24 * 3 * 10 and (T["calls"] == 3).all()
    assert T["has_bin0"].all() and T["n_bin0"].sum() == (g._prep(M, "i_rate", 5, 10)["W"]["bin"] == 0).sum()
    assert np.allclose(T["words_per_second"], 250 / (60 * 1.5))
    # a made-up split: half the people have no bin-0 stretch; differences are the plain group-mean differences
    T2 = dict(T, has_bin0=np.arange(24) < 12)
    rows = fp.bin0_description(T2, FEATS, n_redraw=20)
    get = lambda grp, m: next(r for r in rows if r["group"] == grp and r["measure"] == m)
    a, b = get("with_bin0_stretch", "words_per_second"), get("without_bin0_stretch", "words_per_second")
    d = get("difference_with_minus_without", "words_per_second")
    assert d["value"] == pytest.approx(a["value"] - b["value"]) and get("with_bin0_stretch", "people")["value"] == 12
    lev = fp._mean_rows([T["level"][f] for f in FEATS])
    assert get("with_bin0_stretch", "own_pattern_level_16_feature_mean")["value"] == pytest.approx(np.nanmean(lev[:12]))
    assert d["lo"] <= d["hi"]
def test_written_tables_hold_numbers_and_fixed_labels_only(table, tmp_path):
    s = spec(table)
    fp.compute([(s, 4, 4)], tmp_path / "w", 1, 1, lambda *_: None, chunk=2)
    R, point, sh, bt, rr, sr, cr_ = fp.version_tables(s, 4, 4, tmp_path / "w")
    M = g.load_master(table)
    paths = []
    for name, rows in (("ratio", rr), ("series", sr), ("counts", cr_), ("bin0", fp.bin0_description(fp.person_table(M, FEATS, minp=5), FEATS, n_redraw=5))):
        g.write_csv(tmp_path / f"{name}.csv", rows)
        paths.append(tmp_path / f"{name}.csv")
    cells, bad = fp.check_numbers_only(paths)
    assert cells > 0 and bad == 0
