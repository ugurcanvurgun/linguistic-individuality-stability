"""Follow-up 12d (research plan section 12d; added after the main results): topic control for Experiments 1, 2 and 3.
Rules (plan 12d items 3 and 4; the main results stay the ones without topic control; nothing here is tuned on data):
  Covariates  the 10 topic components of each stretch (src/followup_topic_embed.py: MiniLM sentence embedding at a pinned revision, components fitted on the
              50 pilot people and 50 pilot hosts only) enter every fit as 10 extra fixed-effect columns, appended after the columns of the main model. Same
              components in both corpora.
  Exp 1       CANDOR (all calls, 16 features, 500-word stretches) and SPoRC (all, solo and guest episodes, 12 features, 500-word stretches): the main model
              (CANDOR: person, partner, person-call, stretch; fixed conversation number and date) plus the 10 components; SPoRC: (1|host) + (1|episode) fitted
              as an exact crossed REML (the same model as the nested fit of the main run, checked in tests) because the topic columns are stretch-level.
              Same 1,000 person re-draws, same seeds as the main run. The 1,000-word sensitivity is not repeated.
  Exp 2       CANDOR 250-word stretches, bins 0..10, own-pattern curve and partner-pattern curve (the main model with the partner pattern) plus the 10
              components; same bins, rules, 1,000 shuffles (values of y shuffled within calls, topic columns stay with their stretch) and 1,000 re-draws, same seeds.
  Exp 3       SPoRC 250-word stretches, hosts in qualifying categories, solo and guest curves from bin 1 (first 3 minutes left out) and the category-weighted
              guest-minus-solo difference, with the 10 components; same rules, shuffles, re-draws and seeds as the main run.
  Not repeated  all sensitivities (500-word, Audiophile, stretch position, all minutes, within-host, CANDOR aligned), Experiments 4 and 5, 1,000-word Exp 1.
  Report      next to the main numbers (outputs/tables/followups/followup_topic_*.csv); no pass/fail rule; a large change of the rise is reported plainly.
Usage: STUDY1_MAIN_RUN=1 python src/followup_topic.py run --cohort main [--shuffles N --bootstrap N --exp1-bootstrap N] [--work DIR]
       python src/followup_topic.py tables [--work DIR]
"""
from __future__ import annotations
import csv
import json
import os
import sys
import time
from pathlib import Path
import numpy as np
import polars as pl
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import par  # noqa: E402
import study_exps as se  # noqa: E402
LABEL = "added after the main results"
D = ROOT / "data/derived/followup_topic"
OUT = ROOT / "outputs/tables/followups"
TOPIC_COLS = se.TOPIC_COLS
# ------------------------------------------------------------------------------------------------ data
def attach_topic(data, cohort):
    """Add the 10 topic-component columns to the CANDOR and SPoRC window tables (sizes 250 and 500). Every stretch must find its components, and the
    250-word stretches must carry the same minute tag as the main windows (the text was cut again with the same code)."""
    out = dict(data)
    checks = {}
    for name, keys in (("candor", ["person", "conv", "size", "k"]), ("sporc", ["host", "episode", "size", "k"])):
        pcs = pl.read_parquet(D / f"pcs_{cohort}_{name}.parquet")
        d = data[name]
        n0 = d.height
        j = d.join(pcs.rename({"minute": "minute_topic"}), on=keys, how="left")
        sel = j.filter(pl.col("size").is_in([250, 500]))
        missing = int(sel[TOPIC_COLS[0]].null_count())
        s250 = j.filter(pl.col("size") == 250)
        gap = float((s250["minute"] - s250["minute_topic"]).abs().max())
        checks[name] = dict(window_rows=int(n0), rows_after_join=int(j.height), stretches_250=int(s250.height), stretches_500=int((j["size"] == 500).sum()),
                            stretches_without_topic=missing, max_minute_difference_250=gap)
        if j.height != n0 or missing or gap > 1e-6:
            raise RuntimeError(f"topic components do not line up with the windows: {checks[name]}")
        out[name] = j.drop("minute_topic")
    return out, checks
# ------------------------------------------------------------------------------------------------ Exp 1, SPoRC with topic columns
def exp1_sporc_row(d, sess, f, size, subset, y, pid, sid, owner_s, day, S, topic=True):
    """SPoRC Experiment 1 as an exact crossed REML, (1|host) + (1|episode) + stretch residual, fixed intercept, conversation number, date (+ the 10 topic
    components). Same columns as the nested row of src/study_exps.exp1_task; same bootstrap rule (hosts resampled with whole histories, every copy a new
    host with new episodes), same seed tag."""
    import crossed_reml as cr
    import exp1_variance as ev
    convn = se.rank_in_person(owner_s, day, np.arange(owner_s.size))
    if np.std(convn) == 0 or np.std(day) == 0:
        raise ValueError("no_variation_in_conversation_number_or_date")
    Z = np.column_stack([np.ones(owner_s.size), se.zs(convn), se.zs(day)])
    X = Z[sid]
    if topic:
        X = np.column_stack([X, d.select(TOPIC_COLS).to_numpy().astype(float)])
    def fit_rows(yy, pp, cc, XX, start=None):
        r = cr.Crossed(XX, [pp, cc]).fit(yy, start=start)
        v = np.append(r["var"], r["sigma2"])
        return dict(vp=v[0], vs=v[1], ve=v[2], share_p=v[0] / v.sum(), share_s=v[1] / v.sum(), share_e=v[2] / v.sum(), beta=r["beta"], theta=r["theta"],
                    converged=r["converged"], boundary=bool(np.any(r["theta"] < 1e-4)))
    fit = fit_rows(y, pid, sid, X)
    tag = f"sporc{subset}{f}" + ("" if size == S.exp1_words else f"w{size}")
    rng = np.random.default_rng(np.random.SeedSequence([S.seed, 1, se.crc(tag)]))
    order = np.argsort(pid, kind="stable")
    ys, ps, cs, Xs = y[order], pid[order], sid[order], X[order]
    P = int(ps.max() + 1)
    st = np.searchsorted(ps, np.arange(P))
    ln = np.bincount(ps, minlength=P)
    bs = []
    for _ in range(S.exp1_bootstrap):
        pick = rng.integers(0, P, P)
        lens = ln[pick]
        tot = lens.sum()
        idx = np.repeat(st[pick], lens) + (np.arange(tot) - np.repeat(np.cumsum(lens) - lens, lens))
        newp = np.repeat(np.arange(P), lens)
        newc = cs[idx] + newp * (int(cs.max()) + 1)
        bs.append(fit_rows(ys[idx], newp, newc, Xs[idx], start=fit["theta"]))
    ci = {k: ev.pct_interval([b[k] for b in bs]) for k in ("share_p", "share_s", "share_e")}
    nbar = float(np.mean(np.bincount(sid)))
    vp, vs, ve = fit["vp"], fit["vs"], fit["ve"]
    row = dict(corpus="sporc", subset=subset, feature=f, window_words=size, people=int(owner_s.max() + 1), sessions=int(sess.height), windows=int(y.size),
               var_person=vp, var_conversation=vs, var_window=ve,
               person_share=fit["share_p"], person_share_lo=ci["share_p"][0], person_share_hi=ci["share_p"][1],
               conversation_share=fit["share_s"], conversation_share_lo=ci["share_s"][0], conversation_share_hi=ci["share_s"][1],
               window_share=fit["share_e"], reliability=1 - fit["share_e"], reliability_conversation_mean=(vp + vs) / (vp + vs + ve / nbar),
               within_person_sd=float(np.sqrt(vs + ve)), b_conv_per_sd=float(fit["beta"][1]), b_date_per_sd=float(fit["beta"][2]),
               converged=fit["converged"], boundary=fit["boundary"], boot_reps=len(bs), boot_nonfinite=int(sum(not np.isfinite(b["share_p"]) for b in bs)))
    if f in se.BINOM and d[f + "__den"].null_count() == 0:
        p = d[f + "__num"].to_numpy() / d[f + "__den"].to_numpy()
        bv = float(np.mean(p * (1 - p) / d[f + "__den"].to_numpy())) * se.BINOM[f]
        row["counting_noise_variance"] = bv
        row["window_variance_over_counting_noise"] = ve / bv if bv > 0 else float("nan")
    return row
# ------------------------------------------------------------------------------------------------ run
def exp3_difference(work, d3, S, nw, mn):
    """Category-weighted guest-minus-solo difference with the topic covariates (separate so that it can be rerun alone). Returns its log row."""
    t0 = time.time()
    res = se.run_pool(se.exp3_diff_task, [(f, "sporc3") for f in se.SPORC_FEATURES], d3, S, nw, mn)
    ok = [r[0] for r in res if r[0]]
    se.write_rows(work / "exp3_difference.csv", sorted((x for r in ok for x in r["summary"]), key=lambda r: r["feature"]))
    se.write_rows(work / "exp3_difference_by_category.csv", [x for r in ok for x in r["categories"]])
    row = dict(stage="exp3_difference", tasks=len(se.SPORC_FEATURES), ok=len(ok), errors=sum(1 for r in res if r[1]),
               error_types=sorted({r[1] for r in res if r[1]}), skipped=sum(1 for r in res if r[0] is None and not r[1]),
               seconds=round(time.time() - t0, 1))
    print(json.dumps(row), flush=True)
    return row
def rerun_difference(cohort, work, S):
    """Rerun only the difference stage and replace its entry in run_log.json."""
    nw, mn = par.workers()
    data, _ = attach_topic(se.load_windows(cohort), cohort)
    cat, qualifying, _ = se.sporc_categories(cohort)
    s3_all, _ = se.prepare_exp3(data["sporc"], cat, qualifying, 3)
    d3 = dict(data, sporc3=se.skip_openings(s3_all, S.skip_first_minutes))
    row = exp3_difference(work, d3, S, nw, mn)
    log = [x for x in json.loads((work / "run_log.json").read_text()) if x["stage"] != "exp3_difference"] + [row]
    (work / "run_log.json").write_text(json.dumps(log, indent=1, default=str))
def run(cohort, work, S):
    """Experiments 1, 2 and 3 with topic covariates; raw outputs (same layout as the main run) to `work`. Returns the stage log."""
    work.mkdir(parents=True, exist_ok=True)
    nw, mn = par.workers()
    data, align = attach_topic(se.load_windows(cohort), cohort)
    log = [dict(stage="alignment", **{f"{c}_{k}": v for c, x in align.items() for k, v in x.items()})]
    # --- Exp 1
    t0 = time.time()
    tasks = [("candor", "all", f, S.exp1_words) for f in se.CANDOR_FEATURES] + [("sporc", sub, f, S.exp1_words) for sub in ("all", "solo", "guest") for f in se.SPORC_FEATURES]
    res = se.run_pool(se.exp1_task, tasks, data, S, nw, mn)
    rows = sorted((r[0] for r in res if r[0]), key=lambda r: (r["corpus"], r["subset"], r["feature"]))
    se.write_rows(work / "exp1_trait_state.csv", rows)
    log.append(dict(stage="exp1", tasks=len(tasks), ok=len(rows), errors=sum(1 for r in res if r[1]), skipped=sum(1 for r in res if r[0] is None and not r[1]),
                    seconds=round(time.time() - t0, 1)))
    print(json.dumps(log[-1]), flush=True)
    # --- Exp 2 (CANDOR main variant)
    t0 = time.time()
    tasks = [dict(dataset="candor", corpus="candor", subset="all", feature=f, size=S.exp2_words, variant="main") for f in se.CANDOR_FEATURES]
    res = se.run_pool(se.exp2_task, tasks, data, S, nw, mn)
    ok = [r[0] for r in res if r[0]]
    se.write_rows(work / "exp2_summary.csv", sorted((x for r in ok for x in r["summary"]), key=lambda r: (r["feature"], r["curve"])))
    se.write_rows(work / "exp2_curves.csv", [c for r in ok for c in r["curve"]])
    se.write_rows(work / "exp2_notes.csv", [n for r in ok for n in r["notes"]])
    log.append(dict(stage="exp2", tasks=len(tasks), ok=len(ok), errors=sum(1 for r in res if r[1]), skipped=sum(1 for r in res if r[0] is None and not r[1]),
                    seconds=round(time.time() - t0, 1)))
    print(json.dumps(log[-1]), flush=True)
    # --- Exp 3 (SPoRC hosts in qualifying categories)
    cat, qualifying, cat_source = se.sporc_categories(cohort)
    s3_all, info = se.prepare_exp3(data["sporc"], cat, qualifying, 3)
    s3 = se.skip_openings(s3_all, S.skip_first_minutes)
    d3 = dict(data, sporc3=s3)
    t0 = time.time()
    tasks = [dict(dataset="sporc3", corpus="sporc", subset=s, feature=f, size=S.exp2_words, variant="main") for s in ("solo", "guest") for f in se.SPORC_FEATURES]
    res = se.run_pool(se.exp2_task, tasks, d3, S, nw, mn)
    ok = [r[0] for r in res if r[0]]
    se.write_rows(work / "exp3_summary.csv", sorted((x for r in ok for x in r["summary"]), key=lambda r: (r["subset"], r["feature"], r["curve"])))
    se.write_rows(work / "exp3_curves.csv", [c for r in ok for c in r["curve"]])
    se.write_rows(work / "exp3_notes.csv", [n for r in ok for n in r["notes"]])
    log.append(dict(stage="exp3_curves", tasks=len(tasks), ok=len(ok), errors=sum(1 for r in res if r[1]), skipped=sum(1 for r in res if r[0] is None and not r[1]),
                    seconds=round(time.time() - t0, 1)))
    print(json.dumps(log[-1]), flush=True)
    log.append(exp3_difference(work, d3, S, nw, mn))
    (work / "run_log.json").write_text(json.dumps(log, indent=1, default=str))
    return log
# ------------------------------------------------------------------------------------------------ tables next to the main numbers
def read(p):
    return list(csv.DictReader(open(p)))
def num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return float("nan")
def r6(v):
    return None if v is None or (isinstance(v, float) and not np.isfinite(v)) else round(float(v), 6)
def write_csv(path, rows):
    cols = list(dict.fromkeys(c for r in rows for c in r))
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
def pca_table():
    p = np.load(D / "pca_pilot.npz")
    e = json.loads((D / "pca_numbers.json").read_text())
    cum = np.cumsum(e["explained_variance_share"])
    return [dict(component=i + 1, explained_variance_share=r6(v), cumulative_share=r6(c), pilot_stretches=e["pilot_stretches"], pilot_stretches_candor=e["pilot_stretches_candor"],
                 pilot_stretches_sporc=e["pilot_stretches_sporc"], pilot_score_sd_before_scaling=r6(float(p["sd"][i])), label=LABEL)
            for i, (v, c) in enumerate(zip(e["explained_variance_share"], cum))]
def tables(work, main=ROOT / "outputs/tables", out=OUT):
    out.mkdir(parents=True, exist_ok=True)
    fam = se.FAMILY
    # Exp 1
    M = {(r["corpus"], r["subset"], r["feature"]): r for r in read(main / "exp1_trait_state.csv")}
    rows = []
    for r in read(work / "exp1_trait_state.csv"):
        m = M[(r["corpus"], r["subset"], r["feature"])]
        row = dict(corpus=r["corpus"], subset=r["subset"], feature=r["feature"], family=fam[r["feature"]], people=int(float(r["people"])), windows=int(float(r["windows"])))
        for nm in ("person_share", "conversation_share", "window_share") + (("partner_share",) if r["corpus"] == "candor" else ()):
            row[f"{nm}_main"], row[f"{nm}_topic"] = r6(num(m[nm])), r6(num(r[nm]))
            if nm == "person_share":
                row["person_share_main_lo"], row["person_share_main_hi"] = r6(num(m["person_share_lo"])), r6(num(m["person_share_hi"]))
                row["person_share_topic_lo"], row["person_share_topic_hi"] = r6(num(r["person_share_lo"])), r6(num(r["person_share_hi"]))
        row["person_share_change"] = r6(num(r["person_share"]) - num(m["person_share"]))
        row["person_share_topic_over_main"] = r6(num(r["person_share"]) / num(m["person_share"])) if num(m["person_share"]) else None
        row["windows_main"] = int(float(m["windows"]))
        row["converged_topic"], row["boot_reps_topic"] = r["converged"], int(float(r["boot_reps"]))
        row["label"] = LABEL
        rows.append(row)
    write_csv(out / "followup_topic_exp1.csv", rows)
    # Exp 2 and Exp 3 summaries and curves
    for tag, sf, cf, keyf in (("exp2", "exp2_summary.csv", "exp2_curves.csv", ("feature", "curve")), ("exp3", "exp3_summary.csv", "exp3_curves.csv", ("subset", "feature", "curve"))):
        M = {tuple(r[k] for k in keyf): r for r in read(main / sf) if r["variant"] == "main"}
        rows = []
        for r in read(work / sf):
            m = M[tuple(r[k] for k in keyf)]
            rows.append(dict(corpus=r["corpus"], subset=r["subset"], feature=r["feature"], family=fam[r["feature"]], curve=r["curve"], start_bin=int(float(r["start_bin"])),
                             people=int(float(r["people"])), people_main=int(float(m["people"])), windows=int(float(r["windows"])), windows_main=int(float(m["windows"])),
                             plateau_bin_main=int(float(m["plateau_bin"])), plateau_bin_topic=int(float(r["plateau_bin"])),
                             rise_main=r6(num(m["rise"])), rise_main_lo=r6(num(m["rise_lo"])), rise_main_hi=r6(num(m["rise_hi"])),
                             rise_topic=r6(num(r["rise"])), rise_topic_lo=r6(num(r["rise_lo"])), rise_topic_hi=r6(num(r["rise_hi"])),
                             rise_change=r6(num(r["rise"]) - num(m["rise"])), p_shuffle_main=r6(num(m["p_shuffle"])), p_shuffle_topic=r6(num(r["p_shuffle"])),
                             detected_main=m["detected"], detected_topic=r["detected"], boot_failed_fits_topic=int(float(r["boot_failed_fits"])), label=LABEL))
        # family means (descriptive): mean over the features of the family of the rise, main and topic
        fams = []
        for key in sorted({(x["corpus"], x["subset"], x["family"], x["curve"]) for x in rows}):
            sub = [x for x in rows if (x["corpus"], x["subset"], x["family"], x["curve"]) == key and x["rise_main"] is not None and x["rise_topic"] is not None]
            if sub:
                fams.append(dict(corpus=key[0], subset=key[1], feature="", family=key[2], curve=key[3], features=len(sub),
                                 rise_main=r6(np.mean([x["rise_main"] for x in sub])), rise_topic=r6(np.mean([x["rise_topic"] for x in sub])),
                                 rise_change=r6(np.mean([x["rise_topic"] - x["rise_main"] for x in sub])), label=LABEL))
        write_csv(out / f"followup_topic_{tag}_summary.csv", rows)
        write_csv(out / f"followup_topic_{tag}_families.csv", fams)
        Mc = {tuple(r[k] for k in keyf) + (r["bin"],): r for r in read(main / cf) if r["variant"] == "main" and r["curve"] in ("self_match", "convergence")}
        rows = []
        for r in read(work / cf):
            if r["curve"] not in ("self_match", "convergence"):
                continue
            m = Mc[tuple(r[k] for k in keyf) + (r["bin"],)]
            rows.append(dict(corpus=r["corpus"], subset=r["subset"], feature=r["feature"], curve=r["curve"], bin=int(float(r["bin"])), minute_start=num(r["minute_start"]),
                             people=int(float(r["people"])), windows=int(float(r["windows"])), coefficient_main=r6(num(m["coefficient"])), se_main=r6(num(m["se"])),
                             coefficient_topic=r6(num(r["coefficient"])), se_topic=r6(num(r["se"])), label=LABEL))
        write_csv(out / f"followup_topic_{tag}_curves.csv", rows)
    # Exp 3 difference
    M = {r["feature"]: r for r in read(main / "exp3_difference.csv")}
    rows = []
    for r in read(work / "exp3_difference.csv"):
        m = M[r["feature"]]
        row = dict(feature=r["feature"], family=fam[r["feature"]], categories_used=int(float(r["categories_used"])), categories_used_main=int(float(m["categories_used"])))
        for nm in ("rise_difference_guest_minus_solo", "rise_difference_lo", "rise_difference_hi", "plateau_minute_difference_guest_minus_solo", "rise_solo_weighted", "rise_guest_weighted"):
            if nm in r:
                row[nm + "_main"], row[nm + "_topic"] = r6(num(m.get(nm))), r6(num(r[nm]))
        row["rise_reading_main"], row["rise_reading_topic"] = m.get("rise_reading"), r.get("rise_reading")
        row["boot_reps_topic"], row["boot_dropped_topic"] = r.get("boot_reps"), r.get("boot_dropped")
        row["label"] = LABEL
        rows.append(row)
    write_csv(out / "followup_topic_exp3_difference.csv", rows)
    write_csv(out / "followup_topic_pca.csv", pca_table())
def manifest(work, total_seconds=None):
    """Append the 12d entry to outputs/tables/followups/followups_manifest.json: versions, seeds, code hashes, runtimes, counts (numbers only)."""
    import importlib.metadata as md
    import followup_a as fa
    log = json.loads((work / "run_log.json").read_text())
    emb = json.loads((D / "embed_info_main.json").read_text())
    pca = json.loads((D / "pca_numbers.json").read_text())
    vers = fa.versions()
    for p in ("torch", "transformers", "sentence-transformers", "tokenizers", "scikit-learn"):
        try:
            vers[p] = md.version(p)
        except md.PackageNotFoundError:
            pass
    import followup_topic_embed as fe
    entry = dict(step="12d topic control", model=fe.MODEL, model_revision=fe.MODEL_REV, device="cpu, local weights; nothing leaves the machine",
                 piece_tokens=fe.PIECE_TOKENS, components=fe.N_PC, pca_fitted_on=dict(pilot_stretches=pca["pilot_stretches"], candor=pca["pilot_stretches_candor"], sporc=pca["pilot_stretches_sporc"]),
                 explained_variance_total=round(pca["explained_total"], 4), embedding=emb,
                 stages=[{k: v for k, v in s.items()} for s in log], shuffles=1000, redraws=1000, exp1_redraws=1000,
                 seeds="as the main run: SeedSequence([20261210, exp, crc32(subset + feature [+ variant])]) per task (exp = 1 for Experiment 1, 2 for Experiment 2, 3 for Experiment 3)",
                 runtime_seconds=total_seconds, versions=vers, label=LABEL, workers=par.workers()[0], OMP_NUM_THREADS=os.environ.get("OMP_NUM_THREADS"),
                 code_hashes=fa.sha(HERE / "followup_topic.py", HERE / "followup_topic_embed.py", HERE / "study_exps.py", HERE / "exp2_minutes.py", HERE / "crossed_reml.py",
                                    HERE / "exp1_partner.py"),
                 not_repeated="sensitivities (500-word, Audiophile, stretch position, all minutes, within-host, CANDOR aligned), Experiments 4 and 5, 1,000-word Exp 1")
    fa.append_manifest(entry, OUT)
    return entry
if __name__ == "__main__":
    mode = sys.argv[1]
    arg = lambda k, d: sys.argv[sys.argv.index(k) + 1] if k in sys.argv else d
    cohort = arg("--cohort", "pilot")
    if mode == "run":
        if cohort == "main" and os.environ.get("STUDY1_MAIN_RUN") != "1":
            sys.exit("refused: --cohort main needs STUDY1_MAIN_RUN=1")
        over = {k: int(v) for k, v in dict(shuffles=arg("--shuffles", None), bootstraps=arg("--bootstrap", None), exp1_bootstrap=arg("--exp1-bootstrap", None)).items()
                if v is not None}
        S = se.Settings.from_config(topic_covariates=True, **over)
        work = Path(arg("--work", str(D / f"out_{cohort}")))
        t0 = time.time()
        run(cohort, work, S)
        print("seconds", round(time.time() - t0, 1))
    elif mode == "rerun_difference":
        os.environ.get("STUDY1_MAIN_RUN") == "1" or sys.exit("refused")
        rerun_difference(cohort, Path(arg("--work", str(D / "out_main"))), se.Settings.from_config(topic_covariates=True))
    elif mode == "tables":
        tables(Path(arg("--work", str(D / "out_main"))))
    elif mode == "manifest":
        print(json.dumps(manifest(Path(arg("--work", str(D / "out_main"))), float(arg("--seconds", 0)) or None)))
