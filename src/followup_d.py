"""Follow-up D (research plan section 12e D; added after the main results; exploratory): how fast the own pattern appears. CANDOR main cohort only.
Rules written here before the real run (the plan fixes items 1-3; the rest are implementation choices made without looking at any match value; none tuned):
  1 Stretch lengths (plan 12e D item 1), cut from the person's own words (non-PROPN, first transcript turn and trimmed turns dropped, as the main windows):
    50 words: all pronouns, I, prepositions, nouns, verbs;  100 words: we, you, auxiliary verbs, negations, conjunctions, adverbs, word commonness;
    250 words: um and uh (filler rate, um ratio) and "yeah, okay" (assent rate);  speaking rate: consecutive pieces holding 15 seconds of the person's own
    speaking time (own-channel word times, pauses up to 1 s bridged as in the speaking-rate gate; calls with a valid channel mapping only; the value is words per
    speaking minute; an unfinished last piece is dropped). Feature definitions and validity rules are those of src/e2e_features.py (at least 60% eligible words).
  2 Position axis = the person's cumulative own words at the stretch midpoint ((k + 0.5) x stretch length); for speaking rate the cumulative own speaking seconds
    at the piece midpoint, multiplied by the cohort median words per speaking second so that every curve sits on one axis in words. Call minutes for the text
    = own words / median words per speaking minute x 2 (each person talks about half the time).
  3 Estimate per feature (z-scored within the feature): the Experiment 2 crossed model y ~ spline(position) + own pattern x spline(position) + (1|person) +
    (1|partner) + (1|conversation), own pattern = leave-one-call-out mean (src/exp2_minutes.py), natural cubic spline with 4 interior knots at the 5, 15, 35, 65
    percent quantiles of the feature's stretch positions and boundary knots at their minimum and maximum (as the precision check, src/followup_a.py; positions in
    thousands of words inside the basis; for the 250-word features an interior knot is moved to at least one stretch length above the previous knot, see knots()), two optimiser starts (lower REML deviance kept) for the point fit. NO person-call term (author decision 30 Nov 2026).
    Later level = mean fitted match over positions 1,500 to 3,990 own words. Words to 90% = first grid position (step 10 words) at which the fitted curve is at or
    above 90% of the later level; undefined when the later level is 0 or below (reported as such, never imputed). A family curve = the mean of the fitted
    curves of its features; the family grid starts at the largest of its features' first stretch midpoints (so no feature is extrapolated). If the curve is at
    90% or more at that first position the result is "at or above 90% from the first stretch".
  4 Interval: 1,000 person re-draws (people resampled with replacement, every extra copy of a person a new person level with its own partner codes), the same
    re-draw for all features, own pattern kept, warm start from the point fit; 95% percentile interval over the re-draws with a defined estimate (blank below 10).
    Seeds SeedSequence([20261240, 1, re-draw]). No pass/fail rule. D is a rough estimate whose intervals are unreliable when the rise starts low
    (invented-data precision check of step A, reported next to the result).
Usage: python src/followup_d.py {build|run} [--redraws N] [--out DIR]
"""
from __future__ import annotations
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "candor"))
import par  # noqa: E402
import exp2_minutes as e2  # noqa: E402
import followup_a as fa  # noqa: E402
SEED_D = 20261240
LABEL = fa.LABEL
OUT = fa.OUT
DATA = ROOT / "data/derived/followup_d_stretches.parquet"
SIZE_OF = {"pronoun_rate": 50, "i_rate": 50, "preposition_rate": 50, "noun_rate": 50, "verb_rate": 50,
           "we_rate": 100, "you_rate": 100, "auxiliary_rate": 100, "negation_rate": 100, "conjunction_rate": 100, "adverb_rate": 100, "log_word_freq": 100,
           "filler_rate": 250, "um_ratio": 250, "assent_rate": 250}
FEATURES = ["i_rate", "we_rate", "you_rate", "pronoun_rate", "preposition_rate", "auxiliary_rate", "negation_rate", "conjunction_rate",
            "noun_rate", "verb_rate", "adverb_rate", "log_word_freq", "speech_rate", "filler_rate", "um_ratio", "assent_rate"]
FAMILY = {"i_rate": "function_words", "we_rate": "function_words", "you_rate": "function_words", "pronoun_rate": "function_words",
          "preposition_rate": "function_words", "auxiliary_rate": "function_words", "negation_rate": "function_words",
          "conjunction_rate": "function_words", "noun_rate": "part_of_speech", "verb_rate": "part_of_speech", "adverb_rate": "part_of_speech",
          "log_word_freq": "lexical_sophistication", "speech_rate": "speech_rate", "filler_rate": "disfluency", "um_ratio": "disfluency",
          "assent_rate": "interaction"}
FAMILIES = ["disfluency", "speech_rate", "interaction", "function_words", "part_of_speech", "lexical_sophistication"]
PIECE_S = 15.0
GAP_S = 1.0
GRID = np.arange(10.0, 4000.0, 10.0)
LATER = GRID >= fa.LATER_FROM
# ------------------------------------------------------------------------------------------------ build the stretches (reads the main-cohort text locally)
_nlp = None
def init_worker():
    global _nlp
    import e2e_features as ef
    _nlp = ef.load_nlp()
def speech_pieces(words):
    """words: (start, end) of one person's own-channel words (non-PROPN) in order of start. Returns [(cumulative speaking seconds at the piece midpoint, words per
    speaking minute)] for consecutive pieces holding PIECE_S seconds of merged speaking time (pauses up to GAP_S bridged); the last unfinished piece is dropped."""
    out, t, t0, n, cur = [], 0.0, 0.0, 0, None
    for a, b in sorted(words):
        if cur is None or a - cur > GAP_S:
            t += b - a
            cur = b
        elif b > cur:
            t += b - cur
            cur = b
        n += 1
        if t - t0 >= PIECE_S:
            out.append(((t0 + t) / 2, 60.0 * n / (t - t0)))
            t0, n = t, 0
    return out
def build_task(t):
    try:
        import e2e_features as ef
        import e2e_pilot as ep
        import build_windows as bw
        own = ef.tag_parts(_nlp, t["own_parts"])
        assent = frozenset(t["assent"])
        rows = []
        for n in (50, 100, 250):
            for k, w in enumerate(ef.cut_windows(own, n)):
                F = ef.window_features(w["words"], n)
                F["assent_rate"] = bw.assent_row(w["words"], n, assent)
                for f, s in SIZE_OF.items():
                    if s == n and F[f]["value"] is not None:
                        rows.append((f, k, (k + 0.5) * n, float(F[f]["value"])))
        if t["channel"] and t["own_parts"]:
            lo, hi = t["own_parts"][0][1], t["own_parts"][-1][2]
            ws = [w for w in t["channel"] if lo <= w[0] <= hi]
            flags = ep.channel_flags(_nlp, [w[2] for w in ws]) if ws else []
            cw = [(a, b) for (a, b, _), ok in zip(ws, flags) if ok]
            for k, (sec, rate) in enumerate(speech_pieces(cw)):
                rows.append(("speech_rate", k, sec, rate))
        return rows, None
    except Exception as e:  # counted, never printed with content
        return [], type(e).__name__
def build():
    import polars as pl
    import build_windows as bw
    t0 = time.time()
    nw, mn = par.workers()
    assent = sorted(bw.main_cfg()["assent_words"])
    tasks = bw.candor_tasks("main", "naturalturn", assent)
    rows, errs, calls = [], 0, []
    par.wait_memory(mn)
    with mp.Pool(nw, initializer=init_worker) as pool:
        for i, (r, e) in enumerate(pool.imap(build_task, par.guarded(iter(tasks), mn), chunksize=2)):
            tk = tasks[i]
            errs += e is not None
            key = tk["key"]
            rows += [(key[0], key[1], key[2], key[3], f, k, p, v) for f, k, p, v in r]
            calls.append(key)
    df = pl.DataFrame(rows, schema=["person", "conv", "partner", "day", "feature", "k", "pos", "value"], orient="row")
    df.write_parquet(DATA)
    info = dict(person_calls=len(tasks), people=len({k[0] for k in calls}), errors=errs, stretches=int(df.height), seconds=round(time.time() - t0), workers=nw)
    print(json.dumps(info), flush=True)
    return info
# ------------------------------------------------------------------------------------------------ estimate
_G = {}
def feature_tables(d=None):
    """One dict per feature: z-scored y, global person / partner / conversation codes, positions, knots, own pattern, rows with an own pattern."""
    import polars as pl
    d = pl.read_parquet(DATA) if d is None else d
    person_all = np.unique(d["person"].to_numpy())
    P = person_all.size
    partner_all = np.unique(np.where(d["partner"].to_numpy() == "none", "none_" + d["conv"].to_numpy(), d["partner"].to_numpy()))
    conv_all = np.unique(d["conv"].to_numpy())
    out = {}
    for f in FEATURES:
        s = d.filter(pl.col("feature") == f).sort(["person", "conv", "k"])
        if s.height == 0:
            continue
        person = np.searchsorted(person_all, s["person"].to_numpy())
        pa = np.where(s["partner"].to_numpy() == "none", "none_" + s["conv"].to_numpy(), s["partner"].to_numpy())
        partner = np.searchsorted(partner_all, pa)
        conv = np.searchsorted(conv_all, s["conv"].to_numpy())
        _, call = np.unique(person.astype(np.int64) * (conv_all.size + 1) + conv, return_inverse=True)
        W = dict(person=person, call=call, n_people=P, n_calls=int(call.max() + 1))
        y = e2.zscore(s["value"].to_numpy().astype(float))
        pos = s["pos"].to_numpy().astype(float)
        if f == "speech_rate":
            pass                                                        # converted to words by the caller (needs the cohort median)
        out[f] = dict(W=W, y=y, pos=pos, person=person, partner=partner, conv=conv, k=s["k"].to_numpy(), n_calls=W["n_calls"])
    return out, P, int(partner_all.size)
def knots(pos, size):
    """Boundary knots at the minimum and maximum, interior knots at the quantiles of followup_a.KNOT_Q. Stretch positions are discrete, so for the 250-word
    features the 5 percent quantile equals the first stretch midpoint (the boundary knot) and the 15 percent quantile is the second midpoint: an interior knot is
    therefore moved up to at least one stretch length above the previous knot (written before any real fit; unchanged for the 50- and 100-word features)."""
    kn, prev = [], float(pos.min())
    for q in np.quantile(pos, fa.KNOT_Q):
        prev = max(float(q), prev + (size if size else 1.0))
        kn.append(prev)
    return np.concatenate([[pos.min()], kn, [pos.max()]])
def prepare(F, P, wps):
    """Position in words, knots, own pattern, row bookkeeping for the re-draws."""
    for f, t in F.items():
        if f == "speech_rate":
            t["pos"] = t["pos"] * wps
        t["knots"] = knots(t["pos"], SIZE_OF.get(f, 0))
        t["own"] = e2.patterns(t["W"], t["y"])[0]
        ok = np.isfinite(t["own"])
        t["sel"] = np.where(ok)[0]
        o = np.argsort(t["person"][t["sel"]], kind="stable")
        t["r_sorted"] = t["sel"][o]
        t["st"] = np.searchsorted(t["person"][t["r_sorted"]], np.arange(P))
        t["ln"] = np.bincount(t["person"][t["sel"]], minlength=P)
        t["Bgrid"] = fa.ns_basis(GRID, t["knots"])
        t["start_pos"] = float(t["pos"].min())
    return F
def fit_curve(t, idx=None, newp=None, newq=None, start=None):
    """Fitted match to own pattern on GRID (and the REML theta). Mirrors followup_a.d_estimate with the curve returned."""
    import crossed_reml as cr
    sel = t["sel"] if idx is None else idx
    B = fa.ns_basis(t["pos"][sel], t["knots"])
    X = np.column_stack([B, B * t["own"][sel][:, None]])
    fac = [t["person"][sel] if newp is None else newp, t["partner"][sel] if newq is None else newq, t["conv"][sel]]
    des = cr.Crossed(X, fac)
    ys = t["y"][sel]
    if start is None:
        ZtY, XtY, yy = des.Z.T @ ys, des.X.T @ ys, ys @ ys
        cand = [des.fit(ys), des.fit(ys, start=[0.1, 0.4, 0.5])]
        f = min(cand, key=lambda g: des.deviance(g["theta"], ZtY, XtY, yy)[0])
    else:
        f = des.fit(ys, start=start)
    return t["Bgrid"] @ f["beta"][B.shape[1]:], f["theta"]
def _init(F, qmax):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    _G["F"], _G["qmax"] = F, qmax
def point_task(f):
    t0 = time.time()
    curve, theta = fit_curve(_G["F"][f])
    return f, curve, theta, time.time() - t0
def redraw_task(task):
    b, thetas, P = task
    F, qmax = _G["F"], _G["qmax"]
    rng = np.random.default_rng(np.random.SeedSequence([SEED_D, 1, b]))
    pick = rng.integers(0, P, P)
    copy = e2.copy_number(pick, P)
    out, fail = {}, 0
    t0 = time.time()
    for f, t in F.items():
        lens = t["ln"][pick]
        tot = lens.sum()
        idx = t["r_sorted"][np.repeat(t["st"][pick], lens) + (np.arange(tot) - np.repeat(np.cumsum(lens) - lens, lens))]
        newp = np.repeat(np.arange(P), lens)
        newq = t["partner"][idx] + np.repeat(copy, lens) * qmax
        try:
            out[f] = fit_curve(t, idx=idx, newp=newp, newq=newq, start=thetas[f])[0].astype(np.float32)
        except Exception:
            fail += 1
            out[f] = None
    return b, out, fail, time.time() - t0
def summarize(curve, start_pos):
    """(later level, words to 90%, at-or-above-90%-from-the-first-stretch flag) for a curve on GRID; words nan when the later level is <= 0."""
    later = float(np.mean(curve[LATER]))
    if not later > 0:
        return later, np.nan, False
    ok = np.where((GRID >= start_pos) & (curve >= 0.9 * later))[0]
    if ok.size == 0:
        return later, np.nan, False
    first = GRID[GRID >= start_pos][0]
    return later, float(GRID[ok[0]]), bool(GRID[ok[0]] == first)
def family_curve(curves, feats):
    return np.mean([curves[f] for f in feats], axis=0)
def pct(v, lo=2.5, hi=97.5):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    return (float(np.percentile(v, lo)), float(np.percentile(v, hi))) if v.size >= 10 else (np.nan, np.nan)
def r(x, k=3):
    return "" if x is None or (isinstance(x, float) and not np.isfinite(x)) else round(float(x), k)
def run(n_redraw, out):
    import polars as pl
    t_start = time.time()
    nw, mn = par.workers()
    d = pl.read_parquet(DATA)
    F, P, nq = feature_tables(d)
    sr = d.filter(pl.col("feature") == "speech_rate")
    wpm = float(np.median(sr["value"].to_numpy()))                      # median words per speaking minute over all 15 s pieces
    wps = wpm / 60.0
    prepare(F, P, wps)
    feats = [f for f in FEATURES if f in F]
    to_min = lambda w: w / wpm * 2.0
    with mp.Pool(nw, initializer=_init, initargs=(F, nq)) as pool:
        t0 = time.time()
        pt = {f: (c, th, s) for f, c, th, s in pool.imap_unordered(point_task, feats)}
        t_point = time.time() - t0
        thetas = {f: pt[f][1] for f in feats}
        t0 = time.time()
        res = list(pool.imap(redraw_task, par.guarded(((b, thetas, P) for b in range(n_redraw)), mn), chunksize=1))
        t_redraw = time.time() - t0
    failed = sum(x[2] for x in res)
    fams = {fm: [f for f in feats if FAMILY[f] == fm] for fm in FAMILIES}
    fstart = {fm: max(F[f]["start_pos"] for f in fl) for fm, fl in fams.items() if fl}
    # ---- feature rows
    frows, curve_rows = [], []
    for f in feats:
        t = F[f]
        later, w, at1 = summarize(pt[f][0], t["start_pos"])
        rd = [summarize(x[1][f].astype(float), t["start_pos"]) for x in res if x[1][f] is not None]
        ws = np.array([a[1] for a in rd])
        lo, hi = pct(ws)
        frows.append(dict(family=FAMILY[f], feature=f, stretch_words=SIZE_OF.get(f, "15 seconds of own speech"), people=int(np.unique(t["person"]).size),
                          calls=t["n_calls"], stretches=int(t["pos"].size), first_stretch_midpoint_words=r(t["start_pos"], 1), later_level=r(later, 4),
                          defined=int(later > 0), words_to_90pct=r(w, 0), at_or_above_90pct_from_first_stretch=int(at1), call_minutes=r(to_min(w), 2) if np.isfinite(w) else "",
                          interval_lo_words=r(lo, 0), interval_hi_words=r(hi, 0), redraws=len(rd), redraws_undefined=int(np.sum(~np.isfinite(ws))),
                          share_redraws_undefined=r(float(np.mean(~np.isfinite(ws))) if len(rd) else float("nan"), 4), label=LABEL))
        for g in range(4, GRID.size, 5):                                  # every 50 words
            if GRID[g] >= t["start_pos"]:
                curve_rows.append(dict(feature=f, family=FAMILY[f], own_words=int(GRID[g]), match_to_own_pattern=r(float(pt[f][0][g]), 4), label=LABEL))
    # ---- family rows
    famrows, famcurve = [], []
    for fm, fl in fams.items():
        if not fl:
            continue
        sp = fstart[fm]
        cur = family_curve({f: pt[f][0] for f in fl}, fl)
        later, w, at1 = summarize(cur, sp)
        rc = [family_curve({f: x[1][f].astype(float) for f in fl}, fl) for x in res if all(x[1][f] is not None for f in fl)]
        rd = [summarize(c, sp) for c in rc]
        ws = np.array([a[1] for a in rd])
        lo, hi = pct(ws)
        at1_share = float(np.mean([a[2] for a in rd if np.isfinite(a[1])])) if np.isfinite(ws).any() else float("nan")
        famrows.append(dict(family=fm, features=len(fl), stretch_words="15 seconds of own speech" if fm == "speech_rate" else "/".join(str(s) for s in sorted({SIZE_OF[f] for f in fl})),
                            first_position_words=r(sp, 1), later_level=r(later, 4), defined=int(later > 0), words_to_90pct=r(w, 0),
                            at_or_above_90pct_from_first_stretch=int(at1), call_minutes=r(to_min(w), 2) if np.isfinite(w) else "",
                            interval_lo_words=r(lo, 0), interval_hi_words=r(hi, 0), interval_lo_minutes=r(to_min(lo), 2) if np.isfinite(lo) else "",
                            interval_hi_minutes=r(to_min(hi), 2) if np.isfinite(hi) else "", redraws_requested=n_redraw, redraws_complete=len(rc),
                            redraws_defined=int(np.isfinite(ws).sum()), share_redraws_undefined=r(float(np.mean(~np.isfinite(ws))) if len(rc) else float("nan"), 4),
                            share_defined_redraws_at_first_stretch=r(at1_share, 4), label=LABEL))
        lo_c = np.percentile(rc, 2.5, axis=0) if len(rc) >= 10 else np.full(GRID.size, np.nan)
        hi_c = np.percentile(rc, 97.5, axis=0) if len(rc) >= 10 else np.full(GRID.size, np.nan)
        for g in range(4, GRID.size, 5):
            if GRID[g] >= sp:
                famcurve.append(dict(family=fm, own_words=int(GRID[g]), call_minutes=r(to_min(GRID[g]), 2), match_to_own_pattern=r(float(cur[g]), 4),
                                     pointwise_lo=r(float(lo_c[g]), 4), pointwise_hi=r(float(hi_c[g]), 4), label=LABEL))
    lens = [dict(family=FAMILY[f], feature=f, stretch_words=SIZE_OF.get(f, "15 seconds of own speech"), people=int(np.unique(F[f]["person"]).size), calls=F[f]["n_calls"],
                 stretches=int(F[f]["pos"].size), median_stretches_per_call=float(np.median(np.bincount(F[f]["W"]["call"]))), label=LABEL) for f in feats]
    out.mkdir(parents=True, exist_ok=True)
    fa.write_csv(out / "followup_D_stretch_lengths.csv", lens)
    fa.write_csv(out / "followup_D_family_estimates.csv", famrows)
    fa.write_csv(out / "followup_D_feature_estimates.csv", frows)
    fa.write_csv(out / "followup_D_family_curves.csv", famcurve)
    fa.write_csv(out / "followup_D_feature_curves.csv", curve_rows)
    import csv
    prec = list(csv.DictReader(open(out / "followup_A_D_precision.csv")))
    fa.write_csv(out / "followup_D_precision_check_from_A.csv", [dict(
        built_in_level_reached_at_words=p["built_in_level_reached_at_words"], start_weight=p["start_weight"], true_words_to_90pct=p["true_words_to_90pct"],
        datasets=p["datasets"], estimate_defined=p["estimated"], share_undefined=round(1 - int(p["estimated"]) / int(p["datasets"]), 4), mean_estimate=p["mean_estimate"],
        mean_error_words=p["mean_error"], interval_datasets=p["interval_datasets"], interval_covers_true_share=p["interval_covers_true_share"],
        interval_median_width=p["interval_median_width"], redraws_in_check=p["redraws"], label=LABEL) for p in prec])
    return dict(layout=dict(people=P, stretches_by_feature={f: int(F[f]["pos"].size) for f in feats}, median_words_per_speaking_minute=round(wpm, 2)),
                workers=nw, redraws=n_redraw, failed_feature_fits_in_redraws=int(failed), seconds_point_fits=round(t_point), seconds_redraws=round(t_redraw),
                seed=f"SeedSequence([{SEED_D}, 1, redraw])", step="12e D how fast the own pattern appears")
if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    arg = lambda k, dflt: type(dflt)(sys.argv[sys.argv.index(k) + 1]) if k in sys.argv else dflt
    out = Path(arg("--out", str(OUT)))
    t0 = time.time()
    if mode == "build":
        info = build()
        info.update(step="12e D build stretches")
    elif mode == "run":
        info = run(arg("--redraws", 1000), out)
    else:
        sys.exit(__doc__)
    info.update(runtime_seconds=round(time.time() - t0), versions=fa.versions(),
                code_hashes=fa.sha(__file__, HERE / "followup_a.py", HERE / "exp2_minutes.py", HERE / "crossed_reml.py"), label=LABEL,
                OMP_NUM_THREADS=os.environ.get("OMP_NUM_THREADS"))
    if "--no-manifest" not in sys.argv:
        fa.append_manifest(info, out)
    print(json.dumps(info))
