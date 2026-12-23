"""Follow-up 12e F (added after the main results): assent words ("yeah, okay") in SPoRC.
Why: the plan left assent_rate out of SPoRC before any result, with the reason "SPoRC ASR is unreliable for short words". That reason was never tested; the author
decided (1 Dec 2026) that a feature that exists is used. The main results stay as they are; nothing in the main-run code paths is changed.
Fixed before the run (nothing tuned on data):
  Windows   the SPoRC windows of build_windows.build_sporc (host turns of the main cohort, same text normalisation, proper nouns dropped, 250/500/1000 words,
            same minute tags) plus assent_rate = assent words per 100 words of the stretch, computed by build_windows.assent_row with the word list
            main.assent_words of configs/study.yaml (not changed). The 12 other feature columns are rebuilt and compared with data/derived/main_sporc_windows.parquet.
            Output: data/derived/followup_assent_sporc_windows.parquet (gitignored); the main windows file is not touched.
  Check     assent words per 100 words, um/uh-type filler tokens (um, uh, umm, uhh, er, erm, hmm) per 1,000 words, words and people: host words of the main SPoRC
            cohort and own words of the CANDOR main cohort (same word stream as the windows: main-turn words, proper nouns dropped, all words of the people, not only
            the words inside complete windows).
  Exp 1     assent_rate, 500-word stretches, SPoRC all, solo, guest: study_exps.exp1_task (same model, 1,000 person re-draws, same seed tag).
  Exp 3     assent_rate, 250-word stretches, hosts of qualifying categories, solo and guest curves from bin 1 and the guest-minus-solo difference:
            study_exps.exp2_task and exp3_diff_task (same rules, 1,000 shuffles, 1,000 re-draws, same seed tag).
  E         followup_e.call_levels / analyse on the same host cohort as the 12 features (4+ stretches of 500 words and a value for all 13 features), 200 draws as in
            follow-up E; assent_rate is unit index 12 of the SPoRC list (seed SeedSequence([20261250 or 20261251, 1, 12])). The 12 other rows are recomputed and
            compared with followup_E_people_differ.csv as a check; person share = mean of solo and guest (Experiment 1 Table 2 rule).
Usage: STUDY1_MAIN_RUN=1 python src/followup_assent_sporc.py build        (windows + SPoRC counts; CANDOR counts)
       STUDY1_MAIN_RUN=1 python src/followup_assent_sporc.py run          (Exp 1, Exp 3, E raw outputs to data/derived/followup_assent_sporc/)
       python src/followup_assent_sporc.py tables | manifest
"""
from __future__ import annotations
import csv
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path
import numpy as np
import polars as pl
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "candor"))
import par  # noqa: E402
import build_windows as bw  # noqa: E402
import e2e_features as ef  # noqa: E402
import e2e_pilot as ep  # noqa: E402
import study_exps as se  # noqa: E402
LABEL = "added after the main results"
FEATURE = "assent_rate"
FILLER_TOKENS = frozenset(["um", "uh", "umm", "uhh", "er", "erm", "hmm"])
WORK = ROOT / "data/derived/followup_assent_sporc"
WINDOWS = ROOT / "data/derived/followup_assent_sporc_windows.parquet"
OUT = ROOT / "outputs/tables/followups"
DRAWS_E = 200
# ------------------------------------------------------------------------------------------------ windows and counts (pure functions, tested)
def windows_from_stream(stream, meta, assent):
    """Window rows of one host-episode word stream (list of (word record, time)), exactly as build_windows.sporc_task, plus assent_rate."""
    rows = []
    for n in bw.SIZES:
        for k, w in enumerate(ef.cut_windows(stream, n)):
            feats = ef.window_features(w["words"], n, with_fillers=False)
            feats[FEATURE] = bw.assent_row(w["words"], n, assent)
            rows.append(ep.flat(dict(meta, size=n, k=k, pos=k + 1, minute=w["tag_min"]), "", feats))
    return rows
def stream_counts(stream, assent):
    """(words, assent words, filler tokens) of a word stream: every kept word record counts once; tokens are the lower-cased word tokens."""
    low = [w[0][0] for w in stream]
    return len(low), sum(1 for x in low if x in assent), sum(1 for x in low if x in FILLER_TOKENS)
def rates(words, assent, filler):
    return (100.0 * assent / words if words else float("nan"), 1000.0 * filler / words if words else float("nan"))
def sporc_task(t):
    try:
        stream = ef.tag_parts(bw._nlp, t["parts"])
        meta = dict(host=t["host"], episode=t["episode"], etype=t["etype"], day=t["day"], week=t["week"])
        return windows_from_stream(stream, meta, frozenset(t["assent"])), stream_counts(stream, frozenset(t["assent"])), None
    except Exception as e:
        return [], (0, 0, 0), type(e).__name__
def candor_count_task(t):
    try:
        stream = ef.tag_parts(bw._nlp, t["own_parts"])
        return stream_counts(stream, frozenset(t["assent"])), None
    except Exception as e:
        return (0, 0, 0), type(e).__name__
# ------------------------------------------------------------------------------------------------ build
def build():
    t0 = time.time()
    nw, mn = par.workers()
    assent = sorted(bw.main_cfg()["assent_words"])
    tasks = bw.sporc_tasks("main")
    for t in tasks:
        t["assent"] = assent
    rows, per_host, errs, episodes = [], {}, 0, 0
    par.wait_memory(mn)
    with mp.Pool(nw, initializer=bw.init_worker) as pool:
        for t, (r, c, e) in zip(tasks, pool.imap(sporc_task, par.guarded(iter(tasks), mn), chunksize=2)):
            rows += r
            errs += e is not None
            a = per_host.setdefault(t["host"], np.zeros(3))
            a += c
            episodes += c[0] > 0
    df = pl.DataFrame(rows, infer_schema_length=None)
    df.write_parquet(WINDOWS)
    spo_secs = round(time.time() - t0, 1)
    info = dict(sporc=dict(episodes=len(tasks), episodes_with_host_words=int(episodes), errors=errs, seconds=spo_secs, workers=nw,
                           **{f"windows_{n}": int((df["size"] == n).sum()) for n in bw.SIZES}))
    same = compare_with_main(df)
    info["sporc"]["same_as_main_windows"] = same
    t1 = time.time()
    ctasks = bw.candor_tasks("main", "naturalturn", assent)
    for t in ctasks:
        t["channel"] = None
    per_p, cerrs = {}, 0
    with mp.Pool(nw, initializer=bw.init_worker) as pool:
        for t, (c, e) in zip(ctasks, pool.imap(candor_count_task, par.guarded(iter(ctasks), mn), chunksize=2)):
            cerrs += e is not None
            per_p.setdefault(t["key"][0], np.zeros(3))
            per_p[t["key"][0]] += c
    info["candor"] = dict(person_calls=len(ctasks), errors=cerrs, seconds=round(time.time() - t1, 1), workers=nw)
    WORK.mkdir(parents=True, exist_ok=True)
    check = [check_row("sporc", "host words of the main SPoRC cohort", per_host, "episodes", len(tasks)),
             check_row("candor", "own words of the CANDOR main cohort", per_p, "calls", len(ctasks))]
    (WORK / "check.json").write_text(json.dumps(dict(rows=check, info=info), indent=1))
    print(json.dumps(info), flush=True)
    return info
def check_row(corpus, what, per_person, unit, n_units):
    a = np.array(list(per_person.values()))
    tot = a.sum(0)
    ap, fp = rates(*[tot[i] for i in (0, 1, 2)])
    has = a[:, 0] > 0
    pa = 100.0 * a[has, 1] / a[has, 0]
    pf = 1000.0 * a[has, 2] / a[has, 0]
    return {"corpus": corpus, "words_of": what, "words": int(tot[0]), "people": int(has.sum()), unit: int(n_units),
            "assent_words": int(tot[1]), "assent_per_100_words": ap, "filler_tokens": int(tot[2]), "filler_per_1000_words": fp,
            "assent_per_100_words_median_person": float(np.median(pa)), "filler_per_1000_words_median_person": float(np.median(pf)),
            "assent_per_100_words_p10_person": float(np.percentile(pa, 10)), "assent_per_100_words_p90_person": float(np.percentile(pa, 90)),
            "filler_per_1000_words_p10_person": float(np.percentile(pf, 10)), "filler_per_1000_words_p90_person": float(np.percentile(pf, 90))}
def compare_with_main(df):
    """The 12 other feature columns, keys and minutes of the new windows against the main windows file (read only)."""
    keys = ["host", "episode", "size", "k"]
    new = df.sort(keys)
    old = pl.read_parquet(ROOT / "data/derived/main_sporc_windows.parquet").sort(keys)
    if new.height != old.height or new.select(keys).rows() != old.select(keys).rows():
        return dict(equal=False, rows_new=new.height, rows_main=old.height)
    worst = 0.0
    for c in old.columns:
        if c in keys:
            continue
        a, b = new[c], old[c]
        if a.dtype == pl.String or c in ("etype",):
            if not a.equals(b):
                return dict(equal=False, column=c)
            continue
        x, y = a.to_numpy().astype(float), b.to_numpy().astype(float)
        if not np.array_equal(np.isnan(x), np.isnan(y)):
            return dict(equal=False, column=c, reason="missing differ")
        m = ~np.isnan(x)
        worst = max(worst, float(np.max(np.abs(x[m] - y[m]))) if m.any() else 0.0)
    return dict(equal=bool(worst < 1e-9), rows=old.height, max_abs_difference=worst)
# ------------------------------------------------------------------------------------------------ run
def read(p):
    return list(csv.DictReader(open(p)))
def run(S):
    WORK.mkdir(parents=True, exist_ok=True)
    nw, mn = par.workers()
    sp = pl.read_parquet(WINDOWS).sort(["host", "episode", "size", "k"])
    data = dict(sporc=sp)
    log = []
    t0 = time.time()
    tasks = [("sporc", sub, FEATURE, S.exp1_words) for sub in ("all", "solo", "guest")]
    res = se.run_pool(se.exp1_task, tasks, data, S, nw, mn)
    rows = sorted((r[0] for r in res if r[0]), key=lambda r: r["subset"])
    se.write_rows(WORK / "exp1_trait_state.csv", rows)
    log.append(dict(stage="exp1", tasks=len(tasks), ok=len(rows), errors=sum(1 for r in res if r[1]), error_types=sorted({r[1] for r in res if r[1]}),
                    seconds=round(time.time() - t0, 1)))
    print(json.dumps(log[-1]), flush=True)
    cat, qualifying, _ = se.sporc_categories("main")
    s3_all, info = se.prepare_exp3(data["sporc"], cat, qualifying, 3)
    d3 = dict(data, sporc3=se.skip_openings(s3_all, S.skip_first_minutes))
    t0 = time.time()
    tasks = [dict(dataset="sporc3", corpus="sporc", subset=s, feature=FEATURE, size=S.exp2_words, variant="main") for s in ("solo", "guest")]
    res = se.run_pool(se.exp2_task, tasks, d3, S, nw, mn)
    ok = [r[0] for r in res if r[0]]
    se.write_rows(WORK / "exp3_summary.csv", sorted((x for r in ok for x in r["summary"]), key=lambda r: (r["subset"], r["curve"])))
    se.write_rows(WORK / "exp3_curves.csv", [c for r in ok for c in r["curve"]])
    log.append(dict(stage="exp3_curves", tasks=len(tasks), ok=len(ok), errors=sum(1 for r in res if r[1]), error_types=sorted({r[1] for r in res if r[1]}),
                    seconds=round(time.time() - t0, 1)))
    print(json.dumps(log[-1]), flush=True)
    t0 = time.time()
    res = se.run_pool(se.exp3_diff_task, [(FEATURE, "sporc3")], d3, S, nw, mn)
    ok = [r[0] for r in res if r[0]]
    se.write_rows(WORK / "exp3_difference.csv", [x for r in ok for x in r["summary"]])
    se.write_rows(WORK / "exp3_difference_by_category.csv", [x for r in ok for x in r["categories"]])
    log.append(dict(stage="exp3_difference", tasks=1, ok=len(ok), errors=sum(1 for r in res if r[1]), error_types=sorted({r[1] for r in res if r[1]}),
                    seconds=round(time.time() - t0, 1)))
    print(json.dumps(log[-1]), flush=True)
    log.append(dict(stage="exp3_cohort", **info))
    t0 = time.time()
    rows_e, counts, same = run_e(rows)
    se.write_rows(WORK / "E_rows.csv", rows_e)
    log.append(dict(stage="E", draws=DRAWS_E, cohort=counts, other_12_rows_equal_main_E=same, seconds=round(time.time() - t0, 1)))
    print(json.dumps(log[-1]), flush=True)
    (WORK / "run_log.json").write_text(json.dumps(log, indent=1, default=str))
    return log
def run_e(exp1_rows):
    """Follow-up E numbers for assent_rate (and the 12 other rows as a check against followup_E_people_differ.csv)."""
    import followup_e as fe
    import followup_c as fc
    feats = se.SPORC_FEATURES + [FEATURE]
    D = fe.call_levels(WINDOWS, "host", "episode", feats)
    sh = fc.table2_shares("sporc", se.SPORC_FEATURES)
    sh[FEATURE] = float(np.mean([float(r["person_share"]) for r in exp1_rows if r["subset"] in ("solo", "guest")]))
    rows = fe.analyse("sporc", 1, D, feats, sh, DRAWS_E)
    main = {r["name"]: r for r in read(OUT / "followup_E_people_differ.csv") if r["corpus"] == "sporc" and r["level"] == "feature"}
    same = True
    for r in rows:
        if r["level"] == "feature" and r["name"] != FEATURE:
            m = main[r["name"]]
            for c in ("people", "p10", "p50", "p90", "consistency_r_mean", "between_within_ratio", "alike_ratio_mean"):
                same &= abs(float(r[c]) - float(m[c])) < 1e-3
    return [r for r in rows if r["name"] == FEATURE and r["level"] == "feature"], D["counts"], bool(same)
# ------------------------------------------------------------------------------------------------ tables
def r6(v):
    try:
        v = float(v)
    except (TypeError, ValueError):
        return v
    return None if not np.isfinite(v) else (int(v) if v.is_integer() else round(v, 6))
def write_csv(path, rows):
    cols = list(dict.fromkeys(c for r in rows for c in r))
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
def tables(out=OUT):
    out.mkdir(parents=True, exist_ok=True)
    main = ROOT / "outputs/tables"
    chk = json.loads((WORK / "check.json").read_text())["rows"]
    write_csv(out / "followup_assent_sporc_check.csv", [dict(r, label=LABEL) for r in chk])
    keep1 = ("corpus", "subset", "feature", "people", "sessions", "windows", "person_share", "person_share_lo", "person_share_hi", "conversation_share", "conversation_share_lo",
             "conversation_share_hi", "window_share", "reliability", "within_person_sd", "converged", "boundary", "boot_reps", "boot_nonfinite")
    rows = [dict(source="followup (SPoRC)", **{k: r6(r[k]) if k not in ("corpus", "subset", "feature") else r[k] for k in keep1}, label=LABEL)
            for r in read(WORK / "exp1_trait_state.csv")]
    rows += [dict(source="main run (CANDOR, for comparison)", **{k: r6(r[k]) if k not in ("corpus", "subset", "feature") else r[k] for k in keep1 if k in r}, label=LABEL)
             for r in read(main / "exp1_trait_state.csv") if r["corpus"] == "candor" and r["feature"] == FEATURE]
    write_csv(out / "followup_assent_sporc_exp1.csv", rows)
    s = [dict(source="followup (SPoRC)", **{k: (r6(v) if k not in ("corpus", "subset", "feature", "variant", "curve", "detected") else v) for k, v in r.items()}, label=LABEL)
         for r in read(WORK / "exp3_summary.csv")]
    write_csv(out / "followup_assent_sporc_exp3_summary.csv", s)
    keepc = ("corpus", "subset", "feature", "curve", "bin", "minute_start", "people", "windows", "coefficient", "se")
    write_csv(out / "followup_assent_sporc_exp3_curves.csv",
              [dict(**{k: (r6(r[k]) if k not in ("corpus", "subset", "feature", "curve") else r[k]) for k in keepc}, label=LABEL) for r in read(WORK / "exp3_curves.csv")])
    write_csv(out / "followup_assent_sporc_exp3_difference.csv",
              [dict(**{k: (r6(v) if k not in ("feature", "rise_reading", "plateau_minute_reading") else v) for k, v in r.items()}, label=LABEL) for r in read(WORK / "exp3_difference.csv")])
    e = [dict(source="followup (SPoRC)", **r) for r in read(WORK / "E_rows.csv")]
    e += [dict(source="main run (CANDOR, for comparison)", **r) for r in read(out / "followup_E_people_differ.csv") if r["corpus"] == "candor" and r["name"] == FEATURE and r["level"] == "feature"]
    write_csv(out / "followup_assent_sporc_E.csv", e)
def manifest(total_seconds=None):
    import followup_a as fa
    chk = json.loads((WORK / "check.json").read_text())["info"]
    log = json.loads((WORK / "run_log.json").read_text())
    entry = dict(step="follow-up assent words in SPoRC", feature=FEATURE, word_list="configs/study.yaml main.assent_words (unchanged)", windows_file="data/derived/followup_assent_sporc_windows.parquet (gitignored)",
                 build=chk, stages=log, shuffles=1000, redraws=1000, exp1_redraws=1000, e_draws=DRAWS_E,
                 seeds="as the main run: SeedSequence([20261210, exp, crc32(subset + feature [+ variant])]) (exp 1, 3); E: SeedSequence([20261250 or 20261251, 1, 12])",
                 runtime_seconds=total_seconds, versions=fa.versions(), label=LABEL, workers=par.workers()[0], OMP_NUM_THREADS=os.environ.get("OMP_NUM_THREADS"),
                 code_hashes=fa.sha(HERE / "followup_assent_sporc.py", HERE / "build_windows.py", HERE / "study_exps.py", HERE / "followup_e.py", HERE / "exp2_minutes.py"))
    fa.append_manifest(entry, OUT)
    return entry
if __name__ == "__main__":
    mode = sys.argv[1]
    if mode in ("build", "run") and os.environ.get("STUDY1_MAIN_RUN") != "1":
        sys.exit("refused: reading the main cohort needs STUDY1_MAIN_RUN=1 (author-authorised for this follow-up)")
    t0 = time.time()
    if mode == "build":
        build()
    elif mode == "run":
        run(se.Settings.from_config())
    elif mode == "tables":
        tables()
    elif mode == "manifest":
        print(json.dumps(manifest(float(sys.argv[2]) if len(sys.argv) > 2 else None)))
    print("seconds", round(time.time() - t0, 1))
