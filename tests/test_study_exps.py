import csv
import sys
from pathlib import Path
import numpy as np
import polars as pl
import pytest
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import study_exps as se
PILOT = ROOT / "data/derived/pilot_candor_windows.parquet"
PILOT_SPORC = ROOT / "data/derived/pilot_sporc_windows.parquet"
needs_pilot = pytest.mark.skipif(not (PILOT.exists() and PILOT_SPORC.exists() and (ROOT / "data/derived/e2e_candor_windows.parquet").exists() and (ROOT / "pilot_v2/e2e_exp1.csv").exists() and (ROOT / "pilot_v2/e2e_exp2_summary.csv").exists() and (ROOT / "pilot_v2/e2e_exp2_curves.csv").exists()), reason="needs the pilot windows (data/derived, gitignored) and pilot_v2/e2e_*.csv (not in the share bundle)")
def rows_of(path):
    return list(csv.DictReader(open(path)))
def synthetic_candor(P=60, calls=4, nwin=12, partner_w=0.0, vp=1.0, seed=0, p_assent=None):
    """CANDOR-like window table with invented values: person trait, partner trait weighted by partner_w, call state, window noise."""
    rng = np.random.default_rng(seed)
    theta = rng.normal(0, np.sqrt(vp), P)
    rows = []
    for p in range(P):
        for j in range(calls):
            q = (p + j + 1) % P
            state = rng.normal(0, 0.3)
            for k in range(nwin):
                v = theta[p] + partner_w * theta[q] + state + rng.normal(0, 0.7)
                rows.append(dict(person=f"P{p:03d}", conv=f"C{min(p, q):03d}_{max(p, q):03d}", partner=f"P{q:03d}", day=10 * j + p % 5, size=250, k=k,
                                 pos=k + 1, minute=1.5 * k + 0.5, x=v, x__num=None, x__den=None))
    return pl.DataFrame(rows)
def pilot_row_order(data):
    """Rows of the pilot CANDOR windows in the row order of the pilot end-to-end file. The L-BFGS-B REML search (finite-difference gradients) ends at
    slightly different points in some bins when the rows come in another order (about 0.02 in one bin coefficient), so the regression to the pilot numbers
    needs that order; the pipeline itself sorts rows (person, call, size, k) so that one data set always gives one answer."""
    keys = ["person", "conv", "size", "k"]
    ref = pl.read_parquet(ROOT / "data/derived/e2e_candor_windows.parquet", columns=keys).with_row_index("_o")
    return dict(data, candor=data["candor"].join(ref, on=keys).sort("_o").drop("_o"))
def run_task(fn, task, data, S):
    se._init(data, S)
    return fn(task)
# ------------------------------------------------------------------------------------------------ regression against the pilot run
@needs_pilot
def test_exp1_reproduces_pilot_numbers():
    pilot = {(r["corpus"], r["subset"], r["feature"]): r for r in rows_of(ROOT / "pilot_v2/e2e_exp1.csv")}
    data = se.load_windows("pilot")
    S = se.Settings.pilot_regression()
    for key in [("candor", "all", "i_rate"), ("candor", "all", "filler_rate"), ("sporc", "solo", "you_rate")]:
        row, err, _ = run_task(se.exp1_task, (key[0], key[1], key[2], 500), data, S)
        assert err is None and row is not None
        ref = pilot[key]
        for col in ["people", "sessions", "windows", "var_person", "var_conversation", "var_window", "person_share", "person_share_lo",
                    "person_share_hi", "conversation_share_lo", "conversation_share_hi", "reliability", "within_person_sd", "b_conv_per_sd",
                    "b_date_per_sd", "counting_noise_variance", "window_variance_over_counting_noise"]:
            if col in ref and ref[col] != "":
                assert float(row[col]) == pytest.approx(float(ref[col]), rel=1e-5, abs=1e-8), (key, col)
@needs_pilot
def test_exp2_reproduces_pilot_summary_and_self_match_curve():
    ref_s = {r["feature"]: r for r in rows_of(ROOT / "pilot_v2/e2e_exp2_summary.csv")}
    ref_c = [r for r in rows_of(ROOT / "pilot_v2/e2e_exp2_curves.csv") if r["curve"] == "self_match"]
    data = pilot_row_order(se.load_windows("pilot"))
    S = se.Settings.pilot_regression()
    f = "conjunction_rate"
    out, err, _ = run_task(se.exp2_task, dict(dataset="candor", corpus="candor", subset="all", feature=f, size=250, variant="main"), data, S)
    assert err is None and out is not None
    s = out["summary"][0]
    ref = ref_s[f]
    for col in ["people", "bins", "windows", "plateau_bin", "rise", "rise_lo", "rise_hi", "p_shuffle"]:
        assert float(s[col]) == pytest.approx(float(ref[col]), rel=1e-5, abs=1e-8), col
    assert str(s["detected"]) == ref["detected"]
    cur = [c for c in out["curve"] if c["curve"] == "self_match"]
    refc = [r for r in ref_c if r["feature"] == f]
    assert len(cur) == len(refc) == int(ref["bins"])
    for a, b in zip(cur, refc):
        assert a["coefficient"] == pytest.approx(float(b["coefficient"]), rel=1e-5, abs=1e-8)
        assert a["se"] == pytest.approx(float(b["se"]), rel=1e-5, abs=1e-8)
        assert a["people"] == int(b["people"]) and a["windows"] == int(b["windows"])
    assert cur[0]["label"] == "first_stretch" and all(c["label"] == "" for c in cur[1:])
# ------------------------------------------------------------------------------------------------ synthetic: planted values
def test_settings_from_config_match_main_block_and_pilot_settings():
    S = se.Settings.from_config()
    assert (S.shuffles, S.bootstraps, S.exp1_bootstrap, S.max_bin) == (1000, 1000, 1000, 10)
    assert S.h1_low_contrast == ("you_rate", "adverb_rate") and S.exp2_words == 250 and S.exp1_words == 500
    P = se.Settings.pilot_regression()
    assert (P.seed, P.shuffles, P.bootstraps, P.exp1_bootstrap) == (20261210, 200, 200, 1000)
def test_feature_lists_are_registry_v4_with_assent_rate():
    assert len(se.CANDOR_FEATURES) == 16 and len(se.SPORC_FEATURES) == 12 and len(se.AUDIOPHILE_FEATURES) == 15
    assert "assent_rate" in se.CANDOR_FEATURES and "backchannel_rate" not in se.CANDOR_FEATURES and "propn_rate" not in se.CANDOR_FEATURES
    assert set(se.FAMILY) == set(se.CANDOR_FEATURES) and set(se.H1_HIGH) | set(se.H1_LOW) <= set(se.FAMILY)
def test_exp1_recovers_planted_person_share_and_scale_of_counting_noise():
    rng = np.random.default_rng(1)
    rows = []
    for p in range(80):
        a = rng.normal(0, 1.0)
        for j in range(3):
            s = rng.normal(0, 0.7)
            for k in range(4):
                rows.append(dict(person=f"P{p:03d}", conv=f"C{p:03d}_{j}", partner=f"Q{(p + j + 1) % 80:03d}", day=7 * j + p % 3, size=500, k=k, pos=k + 1, minute=float(k),
                                 x=a + s + rng.normal(0, 1.0), x__num=None, x__den=None))
    d = pl.DataFrame(rows)
    S = se.Settings(exp1_bootstrap=10)
    row, err, _ = run_task(se.exp1_task, ("candor", "all", "x", 500), {"candor": d}, S)
    assert err is None and row["corpus"] == "candor" and row["window_words"] == 500
    assert row["person_share"] == pytest.approx(1 / (1 + 0.49 + 1), abs=0.1)
    assert row["person_share_lo"] <= row["person_share"] <= row["person_share_hi"]
def test_assent_rate_counting_noise_uses_per_100_scale():
    rng = np.random.default_rng(3)
    k = rng.binomial(250, 0.04, 4000)
    rows = [dict(person=f"P{i // 40:03d}", conv=f"C{i // 40:03d}_{(i // 10) % 4}", partner=f"Q{(i // 40 + (i // 10) % 4 + 1) % 100:03d}", day=7 * ((i // 10) % 4) + (i // 40) % 3, size=500, k=i % 10, pos=1, minute=0.0,
                 assent_rate=100 * kk / 250, assent_rate__num=int(kk), assent_rate__den=250) for i, kk in enumerate(k)]
    d = pl.DataFrame(rows)
    row, err, _ = run_task(se.exp1_task, ("candor", "all", "assent_rate", 500), {"candor": d}, se.Settings(exp1_bootstrap=5))
    assert err is None
    assert row["window_variance_over_counting_noise"] == pytest.approx(1.0, rel=0.15)
def test_convergence_curve_has_interval_plateau_and_first_stretch_label():
    d = synthetic_candor(P=150, calls=4, nwin=12, partner_w=0.5, seed=7)
    S = se.Settings(shuffles=6, bootstraps=12, min_people_candor=40)
    out, err, _ = run_task(se.exp2_task, dict(dataset="candor", corpus="candor", subset="all", feature="x", size=250, variant="main"), {"candor": d}, S)
    assert err is None and out is not None
    kinds = {s["curve"]: s for s in out["summary"]}
    assert set(kinds) == {"self_match", "convergence"}
    c = kinds["convergence"]
    assert c["rise_lo"] <= c["rise_hi"] and 0 <= c["plateau_bin"] < c["bins"] and 0 < c["p_shuffle"] <= 1 and np.isfinite(c["rise"])
    conv = [r for r in out["curve"] if r["curve"] == "convergence"]
    assert len(conv) == c["bins"] and conv[0]["label"] == "first_stretch" and all(np.isfinite(r["coefficient"]) for r in conv)
    assert [r["bin"] for r in out["curve"] if r["curve"] == "self_match"] == list(range(c["bins"]))
def test_convergence_is_reported_as_note_when_partners_are_missing():
    d = synthetic_candor(P=60, calls=3, nwin=8, seed=2).with_columns(pl.col("partner") + "_out")        # partners outside the table
    S = se.Settings(shuffles=3, bootstraps=3, min_people_candor=20)
    out, err, _ = run_task(se.exp2_task, dict(dataset="candor", corpus="candor", subset="all", feature="x", size=250, variant="main"), {"candor": d}, S)
    assert err is None and [s["curve"] for s in out["summary"]] == ["self_match"]
    assert out["notes"][0]["note"] == "too_few_partner_windows_in_a_bin"
    assert all(np.isnan(r["coefficient"]) for r in out["curve"] if r["curve"] == "convergence")
def test_position_variant_replaces_minute_bins_by_stretch_position():
    d = synthetic_candor(P=80, calls=4, nwin=12, seed=4)
    S = se.Settings(shuffles=3, bootstraps=3, min_people_candor=20)
    out, err, _ = run_task(se.exp2_task, dict(dataset="candor", corpus="candor", subset="all", feature="x", size=250, variant="position"), {"candor": d}, S)
    assert err is None and out is not None
    cur = [r for r in out["curve"] if r["curve"] == "self_match"]
    assert [r["curve"] for r in out["curve"] if r["curve"] != "self_match"] == ["shuffled_order"] * 3
    assert [r["stretch_position"] for r in cur] == [1.0, 2.0, 3.0] and all(np.isnan(r["minute_start"]) for r in cur)
    assert [s["curve"] for s in out["summary"]] == ["self_match"] and out["summary"][0]["variant"] == "position"
def test_spread_by_bin_removes_counting_noise_and_never_exceeds_observed():
    rng = np.random.default_rng(5)
    rows = []
    for p in range(60):
        for j in range(3):
            for k in range(12):
                n = int(rng.binomial(250, 0.1))
                rows.append(dict(person=f"P{p:03d}", conv=f"C{p:03d}_{j}", partner="none", day=j, size=250, k=k, pos=k + 1, minute=1.5 * k + 0.5,
                                 i_rate=n / 250, i_rate__num=n, i_rate__den=250))
    out, err, _ = run_task(se.spread_task, ("candor", "candor", "i_rate", 250), {"candor": pl.DataFrame(rows)}, se.Settings(min_people_candor=20))
    assert err is None and len(out) >= 4
    for r in out:
        assert r["sd_adjusted"] <= r["sd_observed"] + 1e-12 and r["counting_noise_adjusted"] == 1
    assert np.mean([r["sd_adjusted"] for r in out]) < 0.5 * np.mean([r["sd_observed"] for r in out])      # all variation here is counting noise
def test_late_bins_table_only_has_bins_after_main_range():
    rows = []
    rng = np.random.default_rng(6)
    for p in range(60):
        for j in range(3):
            for k in range(40):
                rows.append(dict(person=f"P{p:03d}", conv=f"C{p:03d}_{j}", partner=f"P{(p + 1) % 60:03d}", day=j, size=250, k=k, pos=k + 1, minute=1.0 * k + 0.5,
                                 x=rng.normal(), x__num=None, x__den=None))
    out, err, _ = run_task(se.late_bins_task, ("candor", "candor", "x", 250), {"candor": pl.DataFrame(rows)}, se.Settings(min_people_candor=20))
    assert err is None and [r["bin"] for r in out] == list(range(11, 14)) and all(r["minute_start"] >= 33 for r in out)
def test_h1_table_lists_every_feature_marks_config_flag_and_contrast():
    rows = []
    for i, f in enumerate(se.CANDOR_FEATURES):
        share = 0.5 if f in se.H1_HIGH else 0.2
        rows.append(dict(corpus="candor", subset="all", feature=f, window_words=500, person_share=share + 0.001 * i, person_share_lo=0.0, person_share_hi=1.0))
    feats, fams = se.h1_tables(rows, ("you_rate", "adverb_rate"))
    assert len(feats) == 16 and [r["rank"] for r in feats] == list(range(1, 17))
    assert {r["feature"] for r in feats if r["h1_low_contrast_flag"] == 1} == {"you_rate", "adverb_rate"}
    assert {r["feature"] for r in feats if r["h1_group"] == "low"} == set(se.H1_LOW) and sum(r["h1_group"] == "high" for r in feats) == 8
    ct = [r for r in fams if r["row_type"] == "contrast"][0]
    assert ct["pairs_high_above_low"] == ct["pairs"] == 32 and ct["difference_high_minus_low"] > 0.25
    assert {r["family"] for r in fams if r["row_type"] == "family"} == set(se.FAMILY.values())
# ------------------------------------------------------------------------------------------------ pilot windows at reduced counts, numbers only
@needs_pilot
def test_pilot_run_at_reduced_counts_writes_numbers_only_csvs(tmp_path):
    data = se.load_windows("pilot")
    S = se.Settings.from_config(shuffles=3, bootstraps=3, exp1_bootstrap=10)
    feats = ["i_rate", "assent_rate", "filler_rate"]
    rows, e1_errors, _ = se.run_exp1(data, S, tmp_path, 1, 0, feats)
    log, e2_errors, _ = se.run_exp2(data, S, tmp_path, 1, 0, feats)
    assert e1_errors == 0 and e2_errors == 0
    assert {r["feature"] for r in rows_of(tmp_path / "exp1_trait_state.csv")} == set(feats)
    assert {r["subset"] for r in rows_of(tmp_path / "exp1_trait_state.csv") if r["corpus"] == "sporc"} == {"all", "solo", "guest"}
    assert not [r for r in rows_of(tmp_path / "exp1_trait_state.csv") if r["feature"] == "assent_rate" and r["corpus"] == "sporc"]
    assert {r["variant"] for r in rows_of(tmp_path / "exp2_sensitivity_summary.csv")} >= {"audiophile", "position"}   # 500-word windows: too few people in the early bins of 50 pilot people
    assert float(rows_of(tmp_path / "exp2_summary.csv")[0]["bins"]) >= 2
    cells, bad = se.check_numbers_only(sorted(tmp_path.glob("*.csv")))
    assert cells > 500 and bad == 0
def test_main_cohort_is_refused_outside_the_main_run(monkeypatch):
    monkeypatch.delenv("STUDY1_MAIN_RUN", raising=False)
    with pytest.raises(SystemExit):
        se.main(["exp1", "--cohort", "main", "--out", "/tmp/never_written"])
# ------------------------------------------------------------------------------------------------ Experiment 3 (setting ladder) on invented hosts
def synthetic_hosts(cats=("K01", "K02", "K03"), hosts_per=30, eps=4, rise_guest=True, rise_solo=False, seed=0, shift=0.0, quals=None):
    """SPoRC-like window table: every host has `eps` episodes of one type, 11 windows (one per 3-minute bin, tags 1.5, 4.5, ...). The window value is
    weight(bin) * host trait + noise; the weight rises over bins for the types in which the rise is planted, else it is 1 everywhere."""
    rng = np.random.default_rng(seed)
    rows, cat = [], {}
    for c in cats:
        for t in ("solo", "guest"):
            for h in range(hosts_per):
                host = f"H{c}{t[0]}{h:03d}"
                cat[host] = c
                theta = rng.normal()
                for e in range(eps):
                    for k in range(11):
                        a = min(1.0, 0.1 + 0.9 * k / 4) if (rise_guest if t == "guest" else rise_solo) else 1.0
                        rows.append(dict(host=host, episode=f"{host}E{e}", etype=t, day=7 * e, week=e + 1, size=250, k=k, pos=k + 1, minute=3.0 * k + 1.5,
                                         x=a * theta + (shift if t == "guest" else 0.0) + rng.normal(0, 0.7), x__num=None, x__den=None))
    return pl.DataFrame(rows), cat
def test_prepare_exp3_keeps_qualifying_categories_and_hosts_with_enough_weeks():
    d, cat = synthetic_hosts(hosts_per=6, eps=4, seed=1)
    first = d["host"][0]
    lone = d.filter((pl.col("host") == first) & (pl.col("week") <= 2)).with_columns(pl.lit("lone").alias("host"), (pl.col("episode") + "L").alias("episode"))
    cat["lone"] = "K01"
    t, info = se.prepare_exp3(pl.concat([d, lone]), cat, {"K01", "K02"}, 3)
    assert set(t["category"]) == {"K01", "K02"} and "lone" not in set(t["host"])
    assert info == dict(hosts_solo=12, hosts_guest=12, hosts=24, categories=2)
def test_exp3_difference_recovers_planted_category_difference_and_not_a_zero_difference():
    S = se.Settings(bootstraps=40, shuffles=3, min_people_sporc=5)
    for planted in (True, False):
        d, cat = synthetic_hosts(rise_guest=planted, seed=3 if planted else 4)
        s3, _ = se.prepare_exp3(d, cat, {"K01", "K02", "K03"}, 3)
        out, err, _ = run_task(se.exp3_diff_task, "x", dict(sporc3=s3), S)
        assert err is None and out is not None
        r = out["summary"][0]
        assert r["categories_used"] == 3 and r["bins_compared"] == 10   # main podcast rule: bins 1..10 (first 3 minutes left out) and r["boot_reps"] >= 30 and len(out["categories"]) == 3
        assert r["rise_difference_lo"] <= r["rise_difference_guest_minus_solo"] <= r["rise_difference_hi"]
        if planted:
            assert r["rise_difference_guest_minus_solo"] > 0.3 and r["rise_difference_lo"] > 0 and r["rise_reading"] == "consistent_with_a_difference"
            assert r["rise_guest_weighted"] > r["rise_solo_weighted"]
        else:
            assert r["rise_difference_lo"] <= 0 <= r["rise_difference_hi"] and r["rise_reading"] == "consistent_with_no_difference"
            assert abs(r["rise_difference_guest_minus_solo"]) < 0.3
def test_exp3_difference_uses_only_categories_with_enough_hosts_in_every_bin():
    d, cat = synthetic_hosts(cats=("K01", "K02"), hosts_per=30, seed=5)
    few = [h for h in cat if cat[h] == "K02" and h.endswith(tuple(f"{i:03d}" for i in range(3, 30)))]        # K02 keeps 3 hosts per type
    d = d.filter(~pl.col("host").is_in(few))
    s3, _ = se.prepare_exp3(d, {h: c for h, c in cat.items() if h not in few}, {"K01", "K02"}, 3)
    out, err, _ = run_task(se.exp3_diff_task, "x", dict(sporc3=s3), se.Settings(bootstraps=12, min_people_sporc=5))
    r = out["summary"][0]
    assert err is None and r["categories_used"] == 1 and r["categories_available"] == 2 and {c["category"] for c in out["categories"]} == {"K01"}
def test_exp3_weights_are_hosts_per_category():
    d, cat = synthetic_hosts(cats=("K01", "K02"), hosts_per=30, seed=6)
    drop = [h for h in cat if cat[h] == "K02" and int(h[-3:]) >= 12]                      # K02: 12 hosts per type, K01: 30
    d = d.filter(~pl.col("host").is_in(drop))
    s3, _ = se.prepare_exp3(d, {h: c for h, c in cat.items() if h not in drop}, {"K01", "K02"}, 3)
    out, err, _ = run_task(se.exp3_diff_task, "x", dict(sporc3=s3), se.Settings(bootstraps=12, min_people_sporc=5))
    w = {c["category"]: c["weight_hosts"] for c in out["categories"]}
    assert err is None and w == {"K01": 60.0, "K02": 24.0}
    r = out["summary"][0]
    cr_ = {c["category"]: c for c in out["categories"]}
    expect = (60 * cr_["K01"]["rise_difference"] + 24 * cr_["K02"]["rise_difference"]) / 84
    assert r["rise_difference_guest_minus_solo"] == pytest.approx(expect)
def test_exp3_curves_by_type_host_description_and_within_host_check():
    d, cat = synthetic_hosts(cats=("K01", "K02"), hosts_per=20, seed=7)
    s3, _ = se.prepare_exp3(d, cat, {"K01", "K02"}, 3)
    S = se.Settings(shuffles=4, bootstraps=4, min_people_sporc=5)
    for sub in ("solo", "guest"):
        out, err, _ = run_task(se.exp2_task, dict(dataset="sporc3", corpus="sporc", subset=sub, feature="x", size=250, variant="main"), dict(sporc3=s3), S)
        assert err is None and out["summary"][0]["people"] == 40 and out["summary"][0]["curve"] == "self_match"
        assert sum(r["curve"] == "self_match" for r in out["curve"]) == 10 and sum(r["curve"] == "shuffled_order" for r in out["curve"]) == 10
    out, err, _ = run_task(se.exp2_task, dict(dataset="sporc3", corpus="sporc", subset="guest", feature="x", size=250, variant="position"), dict(sporc3=s3), S)
    assert [r["stretch_position"] for r in out["curve"] if r["curve"] == "self_match"] == [1.0, 2.0, 3.0]
    desc = {(r["subset"], r["quantity"]): r for r in se.host_description(s3, 250)}
    assert desc[("solo", "host_words_per_episode")]["median"] == 11 * 250 and desc[("guest", "weeks_per_host")]["median"] == 4
    assert desc[("solo", "minutes_to_last_window")]["median"] == pytest.approx(31.5) and desc[("solo", "weeks_per_host")]["hosts"] == 40
    # within-host check: hosts with 2+ weeks of each type
    both = []
    rng = np.random.default_rng(8)
    for h in range(30):
        th = rng.normal()
        for t in ("solo", "guest"):
            for e in range(3):
                for k in range(11):
                    both.append(dict(host=f"B{h:02d}", episode=f"B{h:02d}{t}{e}", etype=t, day=e, week=e + 1, size=250, k=k, pos=k + 1, minute=3.0 * k + 1.5,
                                     x=th + rng.normal(0, 0.7), x__num=None, x__den=None))
    only = pl.DataFrame(both)
    wh = se.prepare_within_host(pl.concat([only, d.filter(pl.col("host") == d["host"][0])]), 2)
    assert wh["host"].n_unique() == 30
    out, err, _ = run_task(se.within_host_task, ("x", "guest"), dict(sporc_both=wh), S)
    assert err is None and out["summary"][0]["people"] == 30 and len(out["curve"]) == 10 and "rise_lo" not in out["summary"][0]
def test_exp3_output_files_are_numbers_only_and_worded_consistent_with(tmp_path):
    d, cat = synthetic_hosts(cats=("K01", "K02"), hosts_per=20, seed=9)
    d = d.rename({"x": "i_rate", "x__num": "i_rate__num", "x__den": "i_rate__den"})
    S = se.Settings(shuffles=3, bootstraps=6, min_people_sporc=5)
    log, errs, _ = se.run_exp3(dict(sporc=d), S, tmp_path, cat, {"K01", "K02"}, "ladder", 1, 0, ["i_rate"])
    assert errs == 0
    names = {p.name for p in tmp_path.glob("exp3_*.csv")}
    assert names >= {"exp3_summary.csv", "exp3_curves.csv", "exp3_difference.csv", "exp3_difference_by_category.csv", "exp3_host_description.csv",
                     "exp3_within_host_summary.csv", "exp3_sensitivity_position_summary.csv", "exp3_cohort_counts.csv"}
    cells, bad = se.check_numbers_only(sorted(tmp_path.glob("exp3_*.csv")))
    assert cells > 100 and bad == 0
    read = rows_of(tmp_path / "exp3_difference.csv")[0]
    assert read["rise_reading"].startswith("consistent_with") and "specific" not in " ".join(read.values())
    assert [r["curve"] for r in rows_of(tmp_path / "exp3_summary.csv")] == ["self_match", "self_match"]
# ------------------------------------------------------------------------------------------------ Experiment 4 (practice) on invented people
def synthetic_practice(P=160, slope=0.0, attr=0.0, inter=0.0, seed=0):
    """CANDOR-like window table with 2 to 7 calls per person (not all people have 5+), 10 windows per call (tags 0.5, 2, 3.5, ... minutes).
    Window value = person trait (weight 1 + inter * (conversation number - 3)) + slope * conversation number + attr * (total calls - 4.5) + noise."""
    rng = np.random.default_rng(seed)
    ncalls = rng.integers(2, 8, P)
    theta = rng.normal(0, 0.7, P)
    rows = []
    for p in range(P):
        days = np.cumsum(rng.integers(10, 40, ncalls[p]))
        for j in range(ncalls[p]):
            q = (p + j + 1) % P
            cn = min(j + 1, 5)
            state = rng.normal(0, 0.3)
            for k in range(10):
                v = theta[p] * (1 + inter * (cn - 3)) + slope * cn + attr * (ncalls[p] - 4.5) + state + rng.normal(0, 0.8)
                rows.append(dict(person=f"P{p:03d}", conv=f"C{min(p, q):03d}_{max(p, q):03d}_{j}", partner=f"P{q:03d}", day=int(days[j]), size=250, k=k,
                                 pos=k + 1, minute=1.5 * k + 0.5, x=v, x__num=None, x__den=None))
    return pl.DataFrame(rows)
def test_exp4_recovers_a_planted_conversation_slope_and_does_not_see_a_zero_one():
    S = se.Settings()
    out, err, _ = run_task(se.exp4_task, "x", dict(candor=synthetic_practice(P=300, slope=0.2, seed=1)), S)
    r = out["row"]
    assert err is None and r["convnum_z_3plus"] > 3 and 0.08 < r["convnum_coef_3plus"] < 0.3
    assert r["people_5plus"] < r["people_3plus"] and r["calls_5plus"] < r["calls_3plus"] and r["convnum_se_5plus"] > 0
    assert [l["conversation_number"] for l in out["levels"]] == [1, 2, 3, 4, 5] and out["levels"][4]["mean_value_sd_units"] > out["levels"][0]["mean_value_sd_units"]
    out0, err, _ = run_task(se.exp4_task, "x", dict(candor=synthetic_practice(slope=0.0, seed=2)), S)
    assert err is None and abs(out0["row"]["convnum_z_3plus"]) < 3
def test_exp4_total_calls_covariate_keeps_attrition_from_looking_like_practice():
    out, err, _ = run_task(se.exp4_task, "x", dict(candor=synthetic_practice(P=220, attr=0.4, seed=3)), se.Settings())
    r = out["row"]
    assert err is None and abs(r["convnum_z_3plus"]) < 3 and abs(r["convnum_z_5plus"]) < 3        # people with more calls sit higher, the covariate absorbs it
    import exp4_practice as e4
    d = synthetic_practice(P=220, attr=0.4, seed=3)
    g = d.group_by("person", "conv").agg(pl.col("partner").first(), pl.col("day").first(), pl.col("x").mean().alias("y"), pl.len().alias("n")).sort("person", "conv")
    codes_ = lambda a: np.unique(np.asarray(a), return_inverse=True)[1]
    D = e4.build_calls(codes_(g["person"].to_numpy()), codes_(g["partner"].to_numpy()), np.arange(g.height), g["day"].to_numpy(), g["n"].to_numpy())
    y = (g["y"].to_numpy() - g["y"].mean()) / g["y"].std()
    yy = y[D["conv"].astype(int)]
    b_with, s_with = se.exp4_fit(D, yy)
    b_without, s_without = e4.fit_full(D, yy, use_ncalls=False)
    bs, ss = e4.fit_full(D, yy)
    assert b_with == pytest.approx(bs, abs=0.01) and s_with == pytest.approx(ss, rel=0.05)        # same model as the statsmodels fit of the R6 simulation
    assert abs(b_without / s_without) > abs(b_with / s_with)                                       # leaving the covariate out would show a false trend
def test_exp4_early_minute_self_match_changes_with_conversation_number():
    r = run_task(se.exp4_task, "x", dict(candor=synthetic_practice(P=200, inter=0.35, seed=4)), se.Settings())[0]["row"]
    r0 = run_task(se.exp4_task, "x", dict(candor=synthetic_practice(P=200, inter=0.0, seed=5)), se.Settings())[0]["row"]
    assert r["early_selfmatch_x_convnum_z"] > 2.5 and abs(r0["early_selfmatch_x_convnum_z"]) < 3
    assert r["early_windows"] > 0 and r["early_people"] > 100
def test_exp4_runs_on_pilot_windows_and_writes_numbers_only(tmp_path):
    if not (PILOT.exists() and PILOT_SPORC.exists()):
        pytest.skip("pilot windows not built")
    data = se.load_windows("pilot")
    rows, errs, _ = se.run_exp4(data, se.Settings(), tmp_path, 1, 0, ["i_rate", "assent_rate", "speech_rate"])
    assert errs == 0 and len(rows) == 3
    assert {r["feature"] for r in rows_of(tmp_path / "exp4_practice.csv")} == {"i_rate", "assent_rate", "speech_rate"}
    assert se.check_numbers_only(sorted(tmp_path.glob("exp4_*.csv")))[1] == 0
@needs_pilot
def test_pilot_run_of_experiments_3_and_5_at_reduced_counts_writes_numbers_only_csvs(tmp_path):
    data = se.load_windows("pilot")
    S = se.Settings.from_config(shuffles=3, bootstraps=3, exp1_bootstrap=5)
    feats = ["i_rate", "noun_rate", "assent_rate"]
    se.run_exp1(data, S, tmp_path, 1, 0, feats)
    cat, qual, src = se.sporc_categories("pilot")
    assert src == "pilot_rehearsal_invented_groups" and set(cat.values()) == {"R0", "R1"} and qual == {"R0", "R1"}
    log, errs, _ = se.run_exp3(data, S, tmp_path, cat, qual, src, 1, 0, feats)
    assert errs == 0 and {r["feature"] for r in rows_of(tmp_path / "exp3_summary.csv")} == {"i_rate", "noun_rate"}        # assent_rate is CANDOR-only
    rows, errs, _ = se.run_exp5(data, S, tmp_path, ["i_rate", "assent_rate"])
    assert errs == 0 and {r["feature"] for r in rows if r["row_type"] == "feature"} == {"i_rate", "assent_rate"}
    cells, bad = se.check_numbers_only(sorted(tmp_path.glob("exp[345]_*.csv")))
    assert cells > 300 and bad == 0
def test_main_ladder_categories_come_from_the_metadata_only_cohort_files():
    if not ((ROOT / "data/derived/main_cohort_sporc.csv").exists() and (ROOT / "outputs/tables/ladder_qualifying.csv").exists()):
        pytest.skip("main cohort metadata not built")
    cat, qual, src = se.sporc_categories("main")                 # keys only: no feature value is read
    assert src == "ladder" and len(qual) == 11 and len(cat) == 1860 and set(cat.values()) >= qual
# ------------------------------------------------------------------------------------------------ podcast openings (author decisions 29 Nov 2026)
def dense_hosts(hosts_per=12, eps=4, seed=3):
    """Two windows per 3-minute bin (tags 0.75, 2.25, 3.75, ...); guest tags shifted by 0.5 minute."""
    rng = np.random.default_rng(seed)
    rows, cat = [], {}
    for t in ("solo", "guest"):
        for h in range(hosts_per):
            host = f"HK01{t[0]}{h:03d}"
            cat[host] = "K01"
            theta = rng.normal()
            for e in range(eps):
                for k in range(22):
                    rows.append(dict(host=host, episode=f"{host}E{e}", etype=t, day=7 * e, week=e + 1, size=250, k=k, pos=k + 1, minute=1.5 * k + 0.75 + (0.5 if t == "guest" else 0.0),
                                     x=theta + rng.normal(0, 0.7), x__num=None, x__den=None))
    return pl.DataFrame(rows), cat
def test_skip_rule_removes_exactly_the_stretches_before_minute_3_in_both_episode_types():
    d, _ = dense_hosts()
    S = se.Settings.from_config()
    assert S.skip_first_minutes == 3.0 and S.candor_aligned_start_bin == 1 and se.start_bin_of("sporc3", "main", S) == 1
    out = se.skip_openings(d, S.skip_first_minutes)
    for t in ("solo", "guest"):
        a, b = d.filter(pl.col("etype") == t), out.filter(pl.col("etype") == t)
        assert b.height == a.filter(pl.col("minute") >= 3).height and b["minute"].min() >= 3
        removed = a.join(b.select("episode", "k"), on=["episode", "k"], how="anti")
        assert removed.height > 0 and (removed["minute"] < 3).all()
    assert se.skip_openings(d, 0).height == d.height
def test_main_podcast_curve_starts_at_bin_1_and_all_minutes_sensitivity_at_bin_0():
    d, cat = dense_hosts()
    s3_all, _ = se.prepare_exp3(d, cat, {"K01"}, 3)
    s3 = se.skip_openings(s3_all, 3.0)
    S = se.Settings(shuffles=3, bootstraps=3, min_people_sporc=5)
    data = dict(sporc3=s3, sporc3_all=s3_all)
    out, err, _ = run_task(se.exp2_task, dict(dataset="sporc3", corpus="sporc", subset="solo", feature="x", size=250, variant="main"), data, S)
    cur = [r for r in out["curve"] if r["curve"] == "self_match"]
    assert err is None and cur[0]["bin"] == 1 and cur[0]["minute_start"] == 3.0 and cur[0]["start_bin"] == 1 and cur[0]["label"] == ""
    assert cur[-1]["bin"] == S.max_bin and out["summary"][0]["start_bin"] == 1 and out["summary"][0]["plateau_bin"] >= 1
    out, err, _ = run_task(se.exp2_task, dict(dataset="sporc3_all", corpus="sporc", subset="solo", feature="x", size=250, variant="main"), data, S)
    cur = [r for r in out["curve"] if r["curve"] == "self_match"]
    assert err is None and cur[0]["bin"] == 0 and cur[0]["label"] == "first_stretch" and cur[0]["start_bin"] == 0
def test_candor_aligned_variant_starts_at_bin_1_without_convergence_and_main_stays_at_bin_0():
    d = synthetic_candor(P=80, calls=4, nwin=24, seed=9)
    S = se.Settings(shuffles=3, bootstraps=3, min_people_candor=20)
    out, err, _ = run_task(se.exp2_task, dict(dataset="candor", corpus="candor", subset="all", feature="x", size=250, variant="aligned"), {"candor": d}, S)
    assert err is None and {r["curve"] for r in out["curve"]} == {"self_match", "shuffled_order"}
    assert min(r["bin"] for r in out["curve"]) == 1 and out["summary"][0]["start_bin"] == 1
    out, err, _ = run_task(se.exp2_task, dict(dataset="candor", corpus="candor", subset="all", feature="x", size=250, variant="main"), {"candor": d}, S)
    assert min(r["bin"] for r in out["curve"]) == 0
def test_opening_icc_recovers_a_host_specific_first_stretch():
    rng = np.random.default_rng(11)
    rows = []
    for h in range(60):
        th, intro = rng.normal(0, 0.5), rng.normal(0, 1.5)
        for e in range(4):
            for k in range(6):
                v = th + (intro if k == 0 else 0.0) + rng.normal(0, 1.0)
                rows.append(dict(host=f"H{h:02d}", episode=f"H{h:02d}E{e}", etype="solo", size=250, k=k, pos=k + 1, x=v))
    r = {x["stretch_position"]: x for x in se.opening_icc(pl.DataFrame(rows), "sporc", ["x"], 250, 1) if x["row_type"] == "feature"}
    assert r["1"]["between_person_share"] == pytest.approx((0.25 + 2.25) / 3.5, abs=0.12)
    assert r["3_and_later"]["between_person_share"] == pytest.approx(0.25 / 1.25, abs=0.1) and r["1"]["people"] == 60
