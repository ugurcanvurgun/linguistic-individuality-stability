"""Follow-up W9 (research plan 16k, run as 17ak): recognition confidence by position and clock bin, and the stretch-order series after a confidence
filter. Mac only; the transcripts never leave the machine and no text is written.
Stretch confidence (17ak point 2): the word-weighted mean, over the kept words of the 250-word stretch, of the mean recognition confidence of the turn each
word comes from (the per-word confidence list of a turn cannot be aligned one to one with the kept words, so the turn mean is used).
Usage: STUDY1_MAIN_RUN=1 OMP_NUM_THREADS=1 python src/followup_w9.py {build|describe|filter|run|summarize}"""
from __future__ import annotations
import csv, json, multiprocessing as mp, os, sys, time
from pathlib import Path
import numpy as np
import polars as pl
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE / "candor"))
OUT = ROOT / "outputs/tables/followups"
DER = ROOT / "data/derived"
CONF = DER / "main_candor_windows_confidence.parquet"
SEED0, CODE = 20270101, 109
_nlp = None


def _init():
    global _nlp
    import e2e_features as ef
    _nlp = ef.load_nlp()


def _task(t):
    """One person-call: per 250-word window (k, tag minute, word-weighted turn confidence)."""
    import e2e_features as ef
    stream, conf = [], []
    docs = list(_nlp.pipe([x[0] for x in t["parts"]], batch_size=64))
    for doc, (text, s, e), c in zip(docs, t["parts"], t["conf"]):
        words, pos, m = ef.tag_turn(doc)
        for w, j in zip(words, pos):
            stream.append((w, s + (j + 0.5) / m * (e - s))); conf.append(c)
    out = []
    for k, w in enumerate(ef.cut_windows(stream, 250)):
        out.append((t["key"][0], t["key"][1], k, w["tag_min"], float(np.mean(conf[k * 250:(k + 1) * 250]))))
    return out


def build():
    import build_windows as bw
    import e2e_pilot as ep
    import par
    tt, dropped, el, pk, ck = bw.load_candor_cohort("main")
    cf = pl.read_parquet(ROOT / "data/candor/transcripts/transcript_natural_turn.parquet", columns=["conversation_id", "turn_id", "confidence"])
    # the confidence of a natural turn is a list nested up to 3 deep (one inner list per merged
    # segment); the turn's mean confidence is the mean over all its word values (17ak point 2)
    def _flat(x):
        return [y for e in x for y in _flat(e)] if isinstance(x, list) else [x]
    tconf = {}
    for c, t, v in cf.iter_rows():
        vals = _flat(json.loads(v)) if v and v != "[]" else []
        tconf[(c, int(t))] = float(np.mean(vals)) if vals else np.nan
    calls = {(r["cid"], r["uid"]): r["date"] for r in el.iter_rows(named=True)}
    cids = {c for c, _ in calls}
    prim = tt.filter(pl.col("is_primary") & pl.col("conversation_id").is_in(sorted(cids))).sort(["conversation_id", "turn_id"])
    first_turn = {k[0]: int(g["turn_id"].min()) for k, g in prim.group_by("conversation_id")}
    parts, confs = {}, {}
    for r in prim.iter_rows(named=True):     # the loop of build_windows.candor_tasks_naturalturn, with the turn's confidence kept beside each part
        c, u = r["conversation_id"], r["speaker"]
        if r["turn_id"] in dropped[c] or r["turn_id"] == first_turn[c] or not r["start"] or not r["stop"]:
            continue
        parts.setdefault((c, u), []).append((ep.ef_clean(r["utterance"]), r["start"][0], r["stop"][-1]))
        confs.setdefault((c, u), []).append(tconf.get((c, int(r["turn_id"])), np.nan))
    tasks = [dict(key=(pk[u], ck[c]), parts=parts.get((c, u), []), conf=confs.get((c, u), [])) for (c, u) in sorted(calls)]
    nw, mn = par.workers()
    rows = []
    with mp.Pool(nw, initializer=_init) as pool:
        for r in pool.imap(_task, par.guarded(iter(tasks), mn), chunksize=4):
            rows += r
    C = pl.DataFrame(rows, schema=["person", "conv", "k", "minute_check", "confidence"], orient="row")
    M = pl.read_parquet(DER / "main_candor_windows.parquet").filter(pl.col("size") == 250)
    J = M.join(C, on=["person", "conv", "k"], how="left")
    gap = float((J["minute"] - J["minute_check"]).abs().max())
    ok = J.height == M.height and J["confidence"].null_count() == 0 and gap <= 1e-9 and C.height == M.height
    val = dict(check="rebuilt_cut_equals_main_windows", main_rows=M.height, rebuilt_rows=C.height, missing_confidence=int(J["confidence"].null_count()),
               max_minute_diff=gap, ok=bool(ok))
    (DER / "w9_build_validation.json").write_text(json.dumps(val, indent=1)); print(val)
    if not ok:
        sys.exit("W9 build validation failed (16k): nothing else is written")
    J.drop("minute_check").write_parquet(CONF)


def wilson_free_pct(x):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    return (float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5)))


def describe():
    J = pl.read_parquet(CONF)
    v = J["confidence"].to_numpy()
    thr = (float(np.percentile(v, 10)), float(np.percentile(v, 25)))
    (DER / "w9_thresholds.json").write_text(json.dumps(dict(p10=thr[0], p25=thr[1]), indent=1))
    pid = np.unique(J["person"].to_numpy(), return_inverse=True)[1]; P = pid.max() + 1
    pos = J["pos"].to_numpy(); bins = np.floor(J["minute"].to_numpy() / 3).astype(int)
    rows = []
    def grp(mask_fn, label, levels):
        for L in levels:
            m = mask_fn(L)
            out = dict(kind=label, level=int(L), stretches=int(m.sum()), mean_confidence=float(v[m].mean()),
                       share_below_p10=float((v[m] < thr[0]).mean()), share_below_p25=float((v[m] < thr[1]).mean()))
            bt = []
            for r in range(1000):
                w = np.bincount(np.random.default_rng(np.random.SeedSequence([SEED0, CODE, 9, 0, r])).integers(0, P, P), minlength=P)[pid]
                bt.append(np.average(v[m], weights=w[m]) if w[m].sum() else np.nan)
            out["lo"], out["hi"] = wilson_free_pct(bt); rows.append(out)
    grp(lambda L: pos == L, "position", range(1, 7))
    grp(lambda L: bins == L, "clock_bin", range(0, 11))
    diffs = []
    for label, first, later in (("position_1_minus_2_to_6", pos == 1, (pos >= 2) & (pos <= 6)), ("bin_0_minus_1_to_10", bins == 0, (bins >= 1) & (bins <= 10))):
        d0 = v[first].mean() - v[later].mean(); bt = []
        for r in range(1000):
            w = np.bincount(np.random.default_rng(np.random.SeedSequence([SEED0, CODE, 9, 1, r])).integers(0, P, P), minlength=P)[pid]
            bt.append(np.average(v[first], weights=w[first]) - np.average(v[later], weights=w[later]))
        lo, hi = wilson_free_pct(bt)
        diffs.append(dict(contrast=label, difference=float(d0), lo=lo, hi=hi, rule1_says_quality_differs_at_start=bool(abs(d0) > 0.01 and (lo > 0 or hi < 0))))
    pm = np.bincount(pid, v) / np.bincount(pid)
    f = np.where(pos == 1); l = np.where((pos >= 2) & (pos <= 6))
    pf = np.bincount(pid[f], v[f], P) / np.maximum(np.bincount(pid[f], minlength=P), 1)
    pl_ = np.bincount(pid[l], v[l], P) / np.maximum(np.bincount(pid[l], minlength=P), 1)
    ok = (np.bincount(pid[f], minlength=P) > 0) & (np.bincount(pid[l], minlength=P) > 0)
    diffs.append(dict(contrast="corr_person_mean_with_person_first_minus_later", difference=float(np.corrcoef(pm[ok], (pf - pl_)[ok])[0, 1]), lo=np.nan, hi=np.nan,
                      rule1_says_quality_differs_at_start=None))
    import followup_g as g
    g.write_csv(OUT / "followup_W9_confidence_by_cell.csv", rows); g.write_csv(OUT / "followup_W9_confidence_contrasts.csv", diffs)
    g.write_csv(OUT / "followup_W9_thresholds.csv", [dict(percentile=10, threshold=thr[0]), dict(percentile=25, threshold=thr[1])])
    for d in diffs:
        print(d)
    print("thresholds", thr)


def filtered_tables():
    """Two tables with the stretches below each threshold removed; positions rebuilt from the remaining stretches of each side."""
    J = pl.read_parquet(CONF)
    thr = json.loads((DER / "w9_thresholds.json").read_text())
    out = []
    for ti, t in enumerate((thr["p10"], thr["p25"])):
        F = J.filter(pl.col("confidence") >= t).sort(["person", "conv", "k"])
        F = F.with_columns((pl.col("k").rank("ordinal").over(["person", "conv"]).cast(pl.Int64)).alias("pos"))
        p = DER / f"main_candor_windows_conf_t{ti}.parquet"
        F.drop("confidence").write_parquet(p); out.append((ti, p, F.height, F["person"].n_unique()))
    return out


W9_WORK = DER / "followup_w9"


def register(ti):
    """The filtered P version 0 series of threshold ti as a W4 extra series (s = 10 + ti), seeds of 17ak point 4."""
    import followup_p as fp, followup_w4 as w4
    spec = fp.make_spec(ti, table=str(DER / f"main_candor_windows_conf_t{ti}.parquet"), seed_code=CODE, people="all")
    spec["name"] = f"P_conf{ti}"
    w4.EXTRA[10 + ti] = ("P", spec, lambda r, ti=ti: [SEED0, CODE, ti, 2, r], W9_WORK)
    return 10 + ti, spec


def _m2_task(t):
    import followup_w4 as w4
    register(t[0] - 10)
    return w4.task(t)


def run_b():
    import followup_p as fp, followup_w4 as w4, par
    nw, mn = par.workers()
    log = lambda m: print(time.strftime("%H:%M:%S"), m, flush=True)
    for ti in (0, 1):
        s, spec = register(ti)
        fp.compute([(spec, 1000, 0)], W9_WORK, nw, mn, log)
        tasks = [(s, r0, min(r0 + w4.BLOCK, 1000), str(W9_WORK)) for r0 in range(0, 1000, w4.BLOCK) if not w4.chunk_path(W9_WORK, s, r0).exists()]
        log(f"threshold {ti}: M2 chunks to run {len(tasks)}")
        with mp.get_context("spawn").Pool(nw) as pool:
            for i, _ in enumerate(pool.imap_unordered(_m2_task, par.guarded(iter(tasks), mn), chunksize=1)):
                if (i + 1) % 10 == 0:
                    log(f"  {i + 1}/{len(tasks)}")


def summarize_b():
    import followup_g as g, followup_p as fp, followup_w4 as w4
    ref = [r for r in csv.DictReader(open(OUT / "followup_W4_ratio_contrast.csv")) if r["series"] == "P0" and r["row_type"] == "mean_over_features"][0]
    rows, comp = [], []
    for ti in (0, 1):
        s, spec = register(ti)
        R = w4.runner_of(s); point = R.point()
        sh = g.load_reps(spec, 1, 1000, W9_WORK); D = w4.load(s, 1000, W9_WORK)
        rr = fp.drop_rise(g.summarize(R.features, point, (sh[0], sh[1]), (D["beta"], D["rise"]), {1: 0}, 1, ti))
        for r in rr:
            r.update(threshold_index=ti, method="M2p", stretches=int(sum(sum(x.stretches_bin) for x in R.feats) / len(R.feats)), people=R.n)
        rows += rr
        m = [r for r in rr if r["row_type"] == "mean_over_features"][0]
        comp.append(dict(threshold_index=ti, ratio=m["ratio"], ratio_lo=m["ratio_lo"], ratio_hi=m["ratio_hi"], C=m["contrast_C"], C_lo=m["C_lo"], C_hi=m["C_hi"],
                         buildup_claimed=m["buildup_claimed"], unfiltered_ratio_lo=float(ref["ratio_lo"]), unfiltered_ratio_hi=float(ref["ratio_hi"]),
                         unfiltered_C_lo=float(ref["C_lo"]), unfiltered_C_hi=float(ref["C_hi"]),
                         agrees=bool(float(ref["ratio_lo"]) <= m["ratio"] <= float(ref["ratio_hi"]) and float(ref["C_lo"]) <= m["contrast_C"] <= float(ref["C_hi"])),
                         people=R.n))
    g.write_csv(OUT / "followup_W9_filtered_ratio_contrast.csv", rows); g.write_csv(OUT / "followup_W9_filtered_compare.csv", comp)
    for c in comp:
        print(c)


def main():
    if os.environ.get("STUDY1_MAIN_RUN") != "1":
        sys.exit("set STUDY1_MAIN_RUN=1")
    mode = sys.argv[1]
    if mode == "build":
        build()
    elif mode == "describe":
        describe()
    elif mode == "filter":
        for ti, p, n, people in filtered_tables():
            print(ti, p, n, people)
    elif mode == "run":
        run_b()
    elif mode == "summarize":
        summarize_b()


if __name__ == "__main__":
    main()
