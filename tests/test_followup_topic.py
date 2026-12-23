"""Follow-up 12d (topic control): invented data only; no model weights are loaded (torch and the mixed-model library cannot share one process)."""
import sys
from pathlib import Path
import numpy as np
import polars as pl
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))
import exp2_minutes as e2
import followup_topic as ft
import followup_topic_embed as fe
import study_exps as se
from test_exp2_minutes import layout
def _topic_data(seed=0, effect=1.0):
    """Layout with invented values: person trait, a topic score that drifts with minute and moves the value."""
    W = layout(P=60, calls=4, nwin=12, min_people=20)
    r = np.random.default_rng(seed)
    n = W["person"].size
    topic = r.normal(0, 1, (n, 2)) + 0.15 * W["minute"][:, None]
    theta = r.normal(0, 1, W["n_people"])
    y = theta[W["person"]] + effect * topic[:, 0] + r.normal(0, 0.5, n)
    return W, e2.zscore(y), topic
def test_covariates_enter_every_fit_and_none_is_the_main_model():
    W, y, topic = _topic_data()
    a = e2.analyze_full(W, y, np.random.default_rng(1), n_shuffle=3, n_boot=3)
    b = e2.analyze_full(W, y, np.random.default_rng(1), n_shuffle=3, n_boot=3, cov=None)
    assert np.array_equal(a["beta"], b["beta"]) and a["rise"] == b["rise"]
    c = e2.analyze_full(W, y, np.random.default_rng(1), n_shuffle=3, n_boot=3, cov=topic)
    assert c["beta"].shape == a["beta"].shape and not np.allclose(a["beta"], c["beta"])
    # the topic column carries a strong part of the value: with it in the model the residual spread (standard errors) shrinks
    assert np.mean(c["se"]) < np.mean(a["se"])
def test_covariates_follow_the_windows_with_an_own_pattern_and_the_partner_term():
    W, y, topic = _topic_data(seed=2)
    r = e2.analyze_full(W, y, np.random.default_rng(3), n_shuffle=2, n_boot=2, partner_term=True, cov=topic)
    assert len(r["beta_partner"]) == W["n_bins"] and np.isfinite(r["beta"]).all()
def test_sporc_exp1_crossed_row_equals_the_nested_row_without_topic():
    r = np.random.default_rng(4)
    rows = []
    for h in range(40):
        th = r.normal(0, 1)
        for ep in range(4):
            st = r.normal(0, 0.5)
            for k in range(6):
                rows.append(dict(host=f"H{h:02d}", episode=f"E{h:02d}_{ep}", etype="solo", day=10 * ep + h % 3, week=ep, size=500, k=k, pos=k + 1, minute=3.0 * k,
                                 x=th + st + r.normal(0, 0.8), x__num=None, x__den=None, **{c: float(r.normal()) for c in se.TOPIC_COLS}))
    d = pl.DataFrame(rows)
    S = se.Settings(seed=1, exp1_bootstrap=5, topic_covariates=False)
    se._init(dict(sporc=d), S)
    base, err, _ = se.exp1_task(("sporc", "all", "x", 500))
    assert err is None
    sess = d.select("host", "episode", "day").unique().sort("host", "day", "episode").with_columns(pl.int_range(pl.len()).alias("sid"))
    dd = d.join(sess.select("host", "episode", "sid"), on=["host", "episode"])
    owner_s = se.codes(sess["host"].to_numpy())
    new = ft.exp1_sporc_row(dd, sess, "x", 500, "all", dd["x"].to_numpy(), se.codes(dd["host"].to_numpy()), dd["sid"].to_numpy(), owner_s,
                            sess["day"].to_numpy().astype(float), S, topic=False)
    for k in ("person_share", "conversation_share", "window_share", "b_conv_per_sd", "b_date_per_sd"):
        assert abs(base[k] - new[k]) < 2e-3, k
    with_topic = ft.exp1_sporc_row(dd, sess, "x", 500, "all", dd["x"].to_numpy(), se.codes(dd["host"].to_numpy()), dd["sid"].to_numpy(), owner_s,
                                   sess["day"].to_numpy().astype(float), S, topic=True)
    assert np.isfinite(with_topic["person_share"]) and with_topic["boot_reps"] == 5
def test_500_word_topic_vector_is_the_mean_of_its_two_250_word_vectors(tmp_path, monkeypatch):
    r = np.random.default_rng(5)
    E = r.normal(size=(7, 384)).astype(np.float32)
    key = pl.DataFrame(dict(person=["a"] * 5 + ["b"] * 2, conv=["c1"] * 5 + ["c2"] * 2, partner=["q"] * 7, day=[1] * 7, k=[0, 1, 2, 3, 4, 0, 1], minute=np.arange(7.0)))
    monkeypatch.setattr(fe, "D", tmp_path)
    np.save(tmp_path / "emb_t_candor.npy", E)
    key.write_parquet(tmp_path / "emb_t_candor.parquet")
    for c in ("candor", "sporc"):
        np.save(tmp_path / f"emb_t_{c}.npy", E if c == "candor" else E[:0])
    pl.DataFrame(dict(host=[], episode=[], k=[], minute=[]), schema=dict(host=pl.String, episode=pl.String, k=pl.Int64, minute=pl.Float64)).write_parquet(tmp_path / "emb_t_sporc.parquet")
    np.savez(tmp_path / "pca_pilot.npz", mean=E.mean(0).astype(float), comp=np.eye(384)[:10], sd=np.full(10, 2.0))
    fe.scores("t")
    out = pl.read_parquet(tmp_path / "pcs_t_candor.parquet")
    assert out.filter(pl.col("size") == 250).height == 7 and out.filter(pl.col("size") == 500).height == 3
    p5 = out.filter((pl.col("size") == 500) & (pl.col("person") == "a") & (pl.col("k") == 1)).select(se.TOPIC_COLS).to_numpy()[0]
    want = (((E[2].astype(float) + E[3]) / 2 - E.mean(0))[:10]) / 2.0
    assert np.allclose(p5, want)
def test_pca_uses_pilot_text_only(tmp_path, monkeypatch):
    r = np.random.default_rng(6)
    monkeypatch.setattr(fe, "D", tmp_path)
    np.save(tmp_path / "emb_pilot_candor.npy", r.normal(size=(300, 384)).astype(np.float32))
    np.save(tmp_path / "emb_pilot_sporc.npy", r.normal(size=(200, 384)).astype(np.float32))
    out = fe.fit_pca()
    assert out["pilot_stretches"] == 500 and len(out["explained_variance_share"]) == 10
    P = fe.project(r.normal(size=(50, 384)))
    assert P.shape == (50, 10)
