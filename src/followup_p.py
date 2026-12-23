"""Follow-up P (research plan 15a; plan analysis D of the Review 1 revision; added after the main run, after review).
Each speaker's first stretch against later stretches, counted by stretch order within the speaker's own words (positions 1 to 6) and independent of clock bins,
plus a description of who is in clock bin 0 (P5). Estimator, model, z-scoring, own pattern, eligibility, joint re-draw and joint shuffle are those of
follow-up G (src/followup_g.py, plan 12f); this file only replaces the bin of a stretch by its position and restricts the rows to positions 1 to 6.
src/followup_g.py is not changed; its machinery (FeatRun, summarize, series_rows) is reused.
Modes   validate   the clock-bin path of this file against followup_G_series.csv (point fits to 1e-6, interval ends within 0.10 of the G interval width) and the
                   position 1 to 3 point means against exp2_sensitivity_curves.csv (variant position); writes followup_P_validation.csv; exit code 2 if a required
                   check fails (nothing else is then computed or read)
        run        versions 0 (all people) and 1 (balanced panel): fits, tables P1 to P5; refuses to run when the validation file does not show a pass
Seeds   SeedSequence([20270101, 80, v, kind, r]); v = 0 all people, 1 balanced; kind 0 point fit (no random numbers), 1 shuffle replicate, 2 re-draw replicate.
        The validation re-draws use the seeds of follow-up G (code 71) so that the clock-bin path draws the same people as the stored G run.
Usage   STUDY1_MAIN_RUN=1 OMP_NUM_THREADS=1 .venv/bin/python src/followup_p.py validate
        STUDY1_MAIN_RUN=1 OMP_NUM_THREADS=1 .venv/bin/python src/followup_p.py run
"""
from __future__ import annotations
import argparse
import csv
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
import par  # noqa: E402
import exp2_minutes as e2  # noqa: E402
import followup_g as g  # noqa: E402
SEED0 = g.SEED0
CODE_P = 80                                   # ASCII "P"
NPOS = 6
OUT = g.OUT
WORK = ROOT / "data/derived/followup_p"
WORK_VAL = ROOT / "data/derived/followup_p_validation"
VERSIONS = {0: "all people", 1: "balanced panel (every position 1 to 6)"}
# fixed text labels of the output tables (study_exps.check_numbers_only counts any other non-numeric cell as a violation)
LABELS = ({"with_bin0_stretch", "without_bin0_stretch", "difference_with_minus_without", "own_pattern_level_16_feature_mean", "words_per_second", "calls_per_person",
           "stretches_per_person", "people", "calls", "stretches", "bin0_stretches_total", "bin0_stretches_per_person_mean", "share_with_1_bin0_stretch",
           "share_with_2_bin0_stretches", "share_with_3_or_more_bin0_stretches", "people_with_defined_own_pattern_16_feature_mean", "clock_path_vs_G_series",
           "position_point_vs_exp2_position_variant", "2 to 6"} | {f"own_pattern_level_{fam}" for fam in g.FAMILIES})
g.se.LABELS |= LABELS
def check_numbers_only(paths):
    """(cells, cells that are neither numbers nor fixed labels); the plan requires 0 for every table written by this file."""
    return g.se.check_numbers_only(paths)
# ------------------------------------------------------------------------------------------------ position as the bin
def position_prep(M, f, minp=g.MIN_PEOPLE, max_bin=g.MAX_BIN, npos=NPOS):
    """The `followup_g._prep` table of one feature with the bin of a stretch replaced by its position p - 1 (p = k + 1 = order among the person's own
    stretches in the call, counted from the start of the person's words after the dropped first turn). Own pattern and z-scores are those of G (computed on
    all stretches kept by G, before any restriction); stretches at positions above `npos` get bin -1 and are not used. A position is kept while it holds at
    least `minp` people (the rule of the existing position check in study_exps.exp2_task)."""
    P = g._prep(M, f, minp, max_bin)
    pos = P["d"]["pos"].to_numpy()[P["keep"]]
    W = P["W"]
    nb = 0
    while nb < npos and np.unique(W["person"][pos == nb + 1]).size >= minp:
        nb += 1
    bin_ = np.where(pos <= nb, pos - 1, -1)
    P = dict(P)
    P["W"] = dict(W, bin=bin_, n_bins=nb)
    P["ok"] = P["ok"] & (bin_ >= 0)
    return P
def balanced_mask(P, n):
    """People with at least one stretch with a defined own pattern in every bin (position) of the reference feature table P."""
    W, ok = P["W"], P["ok"]
    have = np.zeros((n, W["n_bins"]), bool)
    have[P["gp"][ok], W["bin"][ok]] = True
    return have.all(axis=1)
class PRunner(g.Runner):
    """All features of one version, binned by position ('position') or by clock bin ('clock', the validation path; identical to followup_g.Runner)."""
    def __init__(self, M, spec):
        self.spec = spec
        self.features = list(spec["features"])
        minp, mb, npos = spec.get("minp", g.MIN_PEOPLE), spec.get("max_bin", g.MAX_BIN), spec.get("npos", NPOS)
        self.n_master = M.height
        prep = (lambda f: position_prep(M, f, minp, mb, npos)) if spec["binning"] == "position" else (lambda f: g._prep(M, f, minp, mb))
        ref = spec.get("ref", "i_rate")
        preps = {f: prep(f) for f in self.features}
        n = int(M["_pid"].max()) + 1
        if spec["people"] == "balanced":
            self.mask = balanced_mask(preps[ref] if ref in preps else prep(ref), n)
        else:
            self.mask = g.version_mask(M, spec["people"], ref, minp, mb)
        self.feats = [g.FeatRun(M, f, self.mask, minp, mb, False, False, prep=preps[f]) for f in self.features]
        Bs = {x.B for x in self.feats}
        if len(Bs) != 1:
            raise RuntimeError(f"features have different numbers of positions or bins: {Bs}")
        self.B, self.n = Bs.pop(), self.feats[0].n
        self.gap_calls = [0] * len(self.feats)
_CACHE: dict = {}
def get_runner(spec):
    import json
    key = json.dumps(spec, sort_keys=True, default=str)
    if key not in _CACHE:
        _CACHE.clear()
        _CACHE[key] = PRunner(g.load_master(spec["table"], False), spec)
    return _CACHE[key]
def make_spec(vkey, features=None, table=g.MAIN_TABLE, binning="position", **over):
    base = dict(name="P" if binning == "position" else "Pclock", vkey=vkey, features=list(features or g.FEATURES), table=str(table),
                people="balanced" if vkey == 1 else "all", topic=False, split=False, minp=g.MIN_PEOPLE, max_bin=g.MAX_BIN, ref="i_rate", binning=binning,
                npos=NPOS, seed_code=CODE_P if binning == "position" else g.CODE_G)
    base.update(over)
    return base
# ------------------------------------------------------------------------------------------------ chunks (same cache design as followup_g)
def run_chunk(task):
    """Replicates r0..r1-1 of one kind (1 shuffle, 2 re-draw) of one version, saved to a chunk file. Seeds: SeedSequence([20270101, code, v, kind, r])."""
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    spec, kind, r0, r1, work = task
    path = g.chunk_path(work, spec, kind, r0)
    if path.exists():
        return str(path), 0.0
    t0 = time.time()
    R = get_runner(spec)
    betas, rises, fails = [], [], []
    for r in range(r0, r1):
        rng = np.random.default_rng(np.random.SeedSequence([SEED0, spec["seed_code"], spec["vkey"], kind, r]))
        b, ri, fl = R.shuffle_rep(rng) if kind == 1 else R.redraw_rep(rng)
        betas.append(b); rises.append(ri); fails.append(fl)
    sec = time.time() - t0
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, beta=np.array(betas), rise=np.array(rises), fails=np.array(fails), seconds=sec)
    os.replace(tmp, path)
    return str(path), sec
def compute(specs_counts, work, nw, mn, log=print, chunk=g.CHUNK):
    Path(work).mkdir(parents=True, exist_ok=True)
    tasks = [(spec, kind, r0, min(r0 + chunk, n), str(work)) for spec, ns, nb in specs_counts for kind, n in ((2, nb), (1, ns))
             for r0 in range(0, n, chunk) if not g.chunk_path(work, spec, kind, r0).exists()]
    total, done, t0 = len(tasks), 0, time.time()
    log(f"chunks to run: {total} (workers {nw})")
    if not total:
        return
    def tick():
        el = time.time() - t0
        log(f"  chunks {done}/{total} elapsed {el:.0f}s eta {el / max(done, 1) * (total - done):.0f}s")
    if nw <= 1:
        for t in tasks:
            run_chunk(t); done += 1
            if done % 5 == 0 or done == total:
                tick()
        return
    with mp.get_context("spawn").Pool(nw) as pool:
        for _ in pool.imap_unordered(run_chunk, par.guarded(iter(tasks), mn), chunksize=1):
            done += 1
            if done % 5 == 0 or done == total:
                tick()
# ------------------------------------------------------------------------------------------------ tables P1 to P4
def drop_rise(rows):
    """The plateau-rise columns of followup_g.summarize are not part of P (plan 15a lists P1 to P4 only)."""
    return [{k: v for k, v in r.items() if not k.startswith("rise")} for r in rows]
def version_tables(spec, ns, nb, work):
    R = get_runner(spec)
    point = R.point()
    sh = g.load_reps(spec, 1, ns, work)
    bt = g.load_reps(spec, 2, nb, work)
    counts = dict(people=[x.people_bin for x in R.feats], stretches=[x.stretches_bin for x in R.feats])
    v = spec["vkey"]
    rr = drop_rise(g.summarize(R.features, point, (sh[0], sh[1]), (bt[0], bt[1]), {1: 0}, 1, v))
    for r in rr:
        r["first_position"] = r.pop("first_minute_start")
        r["later_positions"] = f"2 to {R.B}"
        r["positions"] = R.B
    sr = drop_rise(g.series_rows(R.features, point, sh, bt, counts, v, list(range(1, R.B + 1))))
    for r in sr:
        r["position"] = r.pop("bin") + 1
        r.pop("minute_start")
    cr_ = [dict(version=v, feature=f, position=b + 1, people=R.feats[i].people_bin[b], stretches=R.feats[i].stretches_bin[b], panel_people=R.n,
                shuffle_replicates=ns, redraw_replicates=nb, redraws_dropped_for_feature=int((~np.isfinite(bt[1][:, i])).sum()),
                failed_fits_in_redraws=int(bt[2][:, i].sum()), shuffles_dropped_for_feature=int((~np.isfinite(sh[1][:, i])).sum()))
           for i, f in enumerate(R.features) for b in range(R.B)]
    return R, point, sh, bt, rr, sr, cr_
# ------------------------------------------------------------------------------------------------ P5: who is in clock bin 0
def person_table(M, features=None, minp=g.MIN_PEOPLE, max_bin=g.MAX_BIN):
    """Person-level quantities of all people of the table (global person numbers 0..n-1), from the stretches kept by follow-up G (clock bins 0 to 10).
    Returns dict: has_bin0, n_bin0 (stretches in clock bin 0 of the i_rate table), calls, stretches, level[feature] (person mean of the own-pattern values of
    the stretches that have one, z-scored units), words_per_second, and per-feature sample indicators."""
    features = list(features or g.FEATURES)
    n = int(M["_pid"].max()) + 1
    ref = g._prep(M, "i_rate", minp, max_bin)
    gp, call, bin_ = ref["gp"], ref["W"]["call"], ref["W"]["bin"]
    n_bin0 = np.bincount(gp[bin_ == 0], minlength=n)
    stretches = np.bincount(gp, minlength=n)
    calls = np.bincount(np.unique(np.column_stack([gp, call]), axis=0)[:, 0], minlength=n)
    level = {}
    for f in features:
        P = ref if f == "i_rate" else g._prep(M, f, minp, max_bin)
        ok = P["ok"]
        s = np.bincount(P["gp"][ok], P["own"][ok], n)
        c = np.bincount(P["gp"][ok], minlength=n)
        with np.errstate(invalid="ignore", divide="ignore"):
            level[f] = np.where(c > 0, s / c, np.nan)
    sp = M.filter(pl.col("speech_rate__num").is_not_null() & pl.col("speech_rate__den").is_not_null())
    sp_num = np.bincount(sp["_pid"].to_numpy(), sp["speech_rate__num"].to_numpy().astype(float), n)
    sp_den = np.bincount(sp["_pid"].to_numpy(), sp["speech_rate__den"].to_numpy().astype(float), n)
    # speech_rate = words per minute (num = words, den = minutes), so words per second = words / (60 x minutes)
    with np.errstate(invalid="ignore", divide="ignore"):
        wps = np.where(sp_den > 0, sp_num / (60.0 * sp_den), np.nan)
    return dict(n=n, has_bin0=n_bin0 > 0, n_bin0=n_bin0, calls=calls, stretches=stretches, level=level, words_per_second=wps)
def group_stat(values, groups, w):
    """Weighted mean of `values` over the people in `groups` (boolean), weights w (copies of each person in a re-draw); nan when nobody has a value."""
    m = groups & np.isfinite(values) & (w > 0)
    return float((values[m] * w[m]).sum() / w[m].sum()) if m.any() else np.nan
def bin0_description(T, features=None, n_redraw=1000, version=0):
    """Rows of followup_P_bin0_description.csv. For people with and without a clock-bin-0 stretch: counts and means; differences with 95% percentile
    intervals over `n_redraw` person re-draws (the same draws of people as the version-0 re-draws of the fits: SeedSequence([20270101, 80, 0, 2, r]), first
    draw rng.integers(0, n, n))."""
    features = list(features or g.FEATURES)
    n = T["n"]
    has = T["has_bin0"]
    fam_idx = {fam: [f for f in features if g.FAM_OF[f] == fam] for fam in g.FAMILIES}
    measures = {}
    for fam, fs in fam_idx.items():
        if fs:
            measures[f"own_pattern_level_{fam}"] = _mean_rows([T["level"][f] for f in fs])
    measures["own_pattern_level_16_feature_mean"] = _mean_rows([T["level"][f] for f in features])
    measures["words_per_second"] = T["words_per_second"]
    measures["calls_per_person"] = T["calls"].astype(float)
    measures["stretches_per_person"] = T["stretches"].astype(float)
    def stats(w):
        out = {}
        for name, v in measures.items():
            a, b = group_stat(v, has, w), group_stat(v, ~has, w)
            out[name] = (a, b, a - b if np.isfinite(a) and np.isfinite(b) else np.nan)
        return out
    point = stats(np.ones(n))
    draws = []
    for r in range(n_redraw):
        pick = np.random.default_rng(np.random.SeedSequence([SEED0, CODE_P, 0, 2, r])).integers(0, n, n)
        draws.append(stats(np.bincount(pick, minlength=n).astype(float)))
    rows = []
    for name, (a, b, d) in point.items():
        arr = np.array([[x[name][0], x[name][1], x[name][2]] for x in draws])
        for k, (lab, val) in enumerate((("with_bin0_stretch", a), ("without_bin0_stretch", b), ("difference_with_minus_without", d))):
            lo, hi = g.pct(arr[:, k])
            rows.append(dict(version=version, group=lab, measure=name, value=val, lo=lo, hi=hi, redraws=n_redraw,
                             redraws_valid=int(np.isfinite(arr[:, k]).sum())))
    c0 = T["n_bin0"][has]
    rows += [dict(version=version, group="with_bin0_stretch", measure="people", value=int(has.sum()), lo=np.nan, hi=np.nan),
             dict(version=version, group="without_bin0_stretch", measure="people", value=int((~has).sum()), lo=np.nan, hi=np.nan),
             dict(version=version, group="with_bin0_stretch", measure="calls", value=int(T["calls"][has].sum()), lo=np.nan, hi=np.nan),
             dict(version=version, group="without_bin0_stretch", measure="calls", value=int(T["calls"][~has].sum()), lo=np.nan, hi=np.nan),
             dict(version=version, group="with_bin0_stretch", measure="stretches", value=int(T["stretches"][has].sum()), lo=np.nan, hi=np.nan),
             dict(version=version, group="without_bin0_stretch", measure="stretches", value=int(T["stretches"][~has].sum()), lo=np.nan, hi=np.nan),
             dict(version=version, group="with_bin0_stretch", measure="bin0_stretches_total", value=int(c0.sum()), lo=np.nan, hi=np.nan),
             dict(version=version, group="with_bin0_stretch", measure="bin0_stretches_per_person_mean", value=float(c0.mean()), lo=np.nan, hi=np.nan),
             dict(version=version, group="with_bin0_stretch", measure="share_with_1_bin0_stretch", value=float((c0 == 1).mean()), lo=np.nan, hi=np.nan),
             dict(version=version, group="with_bin0_stretch", measure="share_with_2_bin0_stretches", value=float((c0 == 2).mean()), lo=np.nan, hi=np.nan),
             dict(version=version, group="with_bin0_stretch", measure="share_with_3_or_more_bin0_stretches", value=float((c0 >= 3).mean()), lo=np.nan, hi=np.nan)]
    lev = np.isfinite(measures["own_pattern_level_16_feature_mean"])
    rows += [dict(version=version, group=lab, measure="people_with_defined_own_pattern_16_feature_mean", value=int((lev & m).sum()), lo=np.nan, hi=np.nan)
             for lab, m in (("with_bin0_stretch", has), ("without_bin0_stretch", ~has))]
    return rows
def _mean_rows(cols):
    """Row-wise mean of several person-level arrays; nan where any of them is nan."""
    return np.column_stack(cols).mean(axis=1)
# ------------------------------------------------------------------------------------------------ validation
def validation_rows(spec_clock, work, nb, tol_pt=1e-6, tol_frac=0.10):
    """(1) The clock-bin path of this file against followup_G_series.csv (version 0); (2) positions 1 to 3 against exp2_sensitivity_curves.csv (variant position)."""
    R = get_runner(spec_clock)
    point = R.point()
    bt = g.load_reps(spec_clock, 2, nb, work)
    g_rows = {(r["row_type"], r["name"], int(r["bin"])): r for r in csv.DictReader(open(OUT / "followup_G_series.csv"))
              if r["version"] == "0" and r["curve"] == "self_match"}
    rows = []
    bp, bb = point[0], bt[0]
    for rt, name, idx in g.row_defs(R.features):
        P_b, B_b = bp[idx].mean(axis=0), bb[:, idx, :].mean(axis=1)
        for b in range(P_b.size):
            gr = g_rows[(rt, name, b)]
            lo, hi = g.pct(B_b[:, b])
            gl, gh, gc = float(gr["lo"]), float(gr["hi"]), float(gr["coefficient"])
            w = gh - gl
            rows.append(dict(check="clock_path_vs_G_series", row_type=rt, name=name, bin=b, value_P=float(P_b[b]), value_G=gc, diff=float(P_b[b] - gc),
                             lo_P=lo, lo_G=gl, hi_P=hi, hi_G=gh, lo_diff_over_width=(lo - gl) / w, hi_diff_over_width=(hi - gh) / w,
                             ok=bool(abs(P_b[b] - gc) <= tol_pt and abs(lo - gl) <= tol_frac * w and abs(hi - gh) <= tol_frac * w)))
    # (2) the existing position variant of the main run (study_exps.exp2_task, variant "position"): positions 1 to 3, 16-feature mean of the point coefficients
    ex = {}
    for r in csv.DictReader(open(ROOT / "outputs/tables/exp2_sensitivity_curves.csv")):
        if r["variant"] == "position" and r["corpus"] == "candor" and r["curve"] == "self_match" and r["subset"] == "all":
            ex.setdefault(r["feature"], {})[int(r["bin"])] = float(r["coefficient"])
    Rp = get_runner(make_spec(0, table=spec_clock["table"]))
    pb = Rp.point()[0]
    for p in range(3):
        mine = float(pb[:, p].mean())
        theirs = float(np.mean([ex[f][p] for f in g.FEATURES]))
        feat_max = max(abs(pb[i, p] - ex[f][p]) for i, f in enumerate(g.FEATURES))
        rows.append(dict(check="position_point_vs_exp2_position_variant", row_type="mean_over_features", name="all", bin=p, value_P=mine, value_G=theirs,
                         diff=mine - theirs, max_abs_feature_diff=float(feat_max), ok=bool(abs(mine - theirs) <= tol_pt and feat_max <= tol_pt)))
    return rows
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["validate", "run"])
    ap.add_argument("--shuffles", type=int, default=1000)
    ap.add_argument("--redraws", type=int, default=1000)
    ap.add_argument("--table", default=str(g.MAIN_TABLE))
    ap.add_argument("--work", default=None)
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--workers", type=int, default=None)
    a = ap.parse_args(argv)
    if os.environ.get("STUDY1_MAIN_RUN") != "1":
        sys.exit("set STUDY1_MAIN_RUN=1 (the main-cohort tables are read)")
    nw, mn = par.workers()
    if a.workers:
        nw = min(nw, a.workers)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    log = lambda s: print(time.strftime("%H:%M:%S"), s, flush=True)
    t0 = time.time()
    if a.mode == "validate":
        work = Path(a.work or WORK_VAL)
        spec = make_spec(0, table=a.table, binning="clock")
        compute([(spec, 0, a.redraws)], work, nw, mn, log)
        rows = validation_rows(dict(spec, table=a.table), work, a.redraws)
        g.write_csv(out / "followup_P_validation.csv", rows)
        bad = [r for r in rows if not r["ok"]]
        log(f"validation: {len(rows) - len(bad)}/{len(rows)} rows ok")
        for r in bad[:10]:
            log(f"  failing: {r['check']} {r['row_type']} {r['name']} bin {r['bin']}")
        sys.exit(2 if bad else 0)
    work = Path(a.work or WORK)
    val = out / "followup_P_validation.csv"
    if not val.exists() or any(r["ok"] != "True" for r in csv.DictReader(open(val))):
        sys.exit("followup_P_validation.csv is missing or shows a failed check: P is not run (plan 15a)")
    specs = [make_spec(v, table=a.table) for v in VERSIONS]
    compute([(s, a.shuffles, a.redraws) for s in specs], work, nw, mn, log)
    rr, sr, cr_ = [], [], []
    for s in specs:
        _, _, _, _, r1, r2, r3 = version_tables(s, a.shuffles, a.redraws, work)
        rr += r1; sr += r2; cr_ += r3
    g.write_csv(out / "followup_P_ratio_contrast.csv", rr)
    g.write_csv(out / "followup_P_series.csv", sr)
    g.write_csv(out / "followup_P_counts.csv", cr_)
    M = g.load_master(a.table)
    g.write_csv(out / "followup_P_bin0_description.csv", bin0_description(person_table(M), n_redraw=a.redraws))
    cells, bad = check_numbers_only([out / f"followup_P_{n}.csv" for n in ("series", "ratio_contrast", "counts", "bin0_description", "validation")])
    log(f"numbers-only check: {cells} cells, {bad} not numbers or fixed labels")
    if bad:
        sys.exit("a P table holds text that is not a fixed label")
    g.add_manifest(out, dict(step="15a P (versions 0, 1)", shuffles=a.shuffles, redraws=a.redraws, workers=nw, seed=f"SeedSequence([{SEED0}, {CODE_P}, v, kind, r])",
                             runtime_seconds=round(time.time() - t0), versions=g.versions_info(), code_hashes=g.code_hashes(("followup_p.py",)),
                             label="added after the main run, after review"))
    log("tables written")
if __name__ == "__main__":
    main()
