"""Follow-up G (research plan 12f; follow-up, planned after the main results; the main results are unchanged).
The first stretch as a number with an interval: joint re-draw of people and joint within-call shuffle over the 16 features of the main run.
Estimator, model, bins, eligibility and z-scoring are those of the main run (src/exp2_minutes.analyze_full, src/study_exps.exp2_task); this file
only changes how the replicates are drawn: ONE draw of people per re-draw replicate and ONE set of shuffle keys per shuffle replicate, shared by
all features (plan 12f, 'Joint re-draw and joint shuffle'). src/exp2_minutes.py and src/study_exps.py are not changed.
Modes   validate   joint run of version 0 and comparison with outputs/tables/exp2_summary.csv (followup_G_validation.csv); stops with exit code 2 if a
                   required check fails
        run        versions 0..4 (main, balanced panel, exactly 2 calls, 3 or more calls, topic-fixed); writes G1 to G5 tables
        exact      G6: pronoun_rate and you_rate, main and topic-fixed, 10,000 shuffles (single-feature runs)
Replicates are computed in chunks and cached under data/derived/followup_g (one .npz per chunk); a rerun skips finished chunks, seeds do not depend on
the number of workers. Outputs are numbers only.
Usage   STUDY1_MAIN_RUN=1 OMP_NUM_THREADS=1 .venv/bin/python src/followup_g.py validate
        STUDY1_MAIN_RUN=1 OMP_NUM_THREADS=1 .venv/bin/python src/followup_g.py run --versions 0 1 2 3 4
        STUDY1_MAIN_RUN=1 OMP_NUM_THREADS=1 .venv/bin/python src/followup_g.py exact
"""
from __future__ import annotations
import argparse
import csv
import json
import multiprocessing as mp
import os
import sys
import time
import zlib
from pathlib import Path
import numpy as np
import polars as pl
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import par  # noqa: E402
import exp2_minutes as e2  # noqa: E402
import study_exps as se  # noqa: E402
SEED0 = 20270101
CODE_G = 71                                   # ASCII "G"
FEATURES = list(se.CANDOR_FEATURES)           # plan 12f order, index 0 to 15
FAMILIES = ["function_words", "part_of_speech", "lexical_sophistication", "speech_rate", "disfluency", "interaction"]
FAM_OF = dict(se.FAMILY)
OUT = ROOT / "outputs/tables/followups"
WORK = ROOT / "data/derived/followup_g"
MAIN_TABLE = ROOT / "data/derived/main_candor_windows.parquet"
TOPIC_FILE = ROOT / "data/derived/followup_topic/pcs_main_candor.parquet"
MIN_PEOPLE = 20                               # configs/study.yaml main.min_people_bin_candor
MAX_BIN = 10
SIZE = 250
CHUNK = 10
VERSIONS = {0: dict(people="all", topic=False), 1: dict(people="balanced", topic=False), 2: dict(people="calls2", topic=False),
            3: dict(people="calls3p", topic=False), 4: dict(people="all", topic=True)}
EXACT = {10: ("pronoun_rate", False), 11: ("you_rate", False), 20: ("pronoun_rate", True), 21: ("you_rate", True)}
ROW_KEYS = ("person", "call", "conv", "partner", "partner_in", "minute", "bin")
REQUIRED = ("pronoun_rate", "assent_rate", "filler_rate")
# ------------------------------------------------------------------------------------------------ data
def load_master(path=MAIN_TABLE, topic=False, topic_file=None):
    """Stretch table of one build (size 250), rows sorted as `study_exps.load_windows` does, with `_mi` (row number) and `_pid` (person number)."""
    d = pl.read_parquet(path).filter(pl.col("size") == SIZE).sort(["person", "conv", "size", "k"])
    if topic:
        pcs = pl.read_parquet(topic_file or TOPIC_FILE).filter(pl.col("size") == SIZE).rename({"minute": "minute_topic"})
        j = d.join(pcs, on=["person", "conv", "size", "k"], how="left")
        gap = float((j["minute"] - j["minute_topic"]).abs().max())
        if j.height != d.height or j[se.TOPIC_COLS[0]].null_count() or gap > 1e-6:
            raise RuntimeError("topic components do not line up with the stretches")
        d = j.drop("minute_topic")
    people = np.unique(d["person"].to_numpy())
    pid = np.searchsorted(people, d["person"].to_numpy())
    return d.with_columns(pl.Series("_mi", np.arange(d.height)), pl.Series("_pid", pid))
def split_first_bin(d):
    """Minute transform for H version h1: minutes 0 to 1.5 and 1.5 to 3 become two bins of the same code path; later bins shift by one."""
    return d.with_columns(pl.when(pl.col("minute") < 3.0).then(pl.col("minute") * 2.0).otherwise(pl.col("minute") + 3.0).alias("minute"))
def _prep(M, f, minp, max_bin, split=False):
    """One feature as in the main run: its table (stretches with a value), window dict, z-scored values, own pattern. Returns a dict."""
    d = M.filter(pl.col(f).is_not_null() & pl.col(f).is_not_nan())
    if split:
        d = split_first_bin(d)
    W, keep = se.build_w(d, "candor", minp, max_bin)
    y = se.zs(d[f].to_numpy().astype(float))[keep]
    own = e2.patterns(W, y)[0]
    return dict(d=d, W=W, keep=keep, y=y, own=own, ok=np.isfinite(own), mi=d["_mi"].to_numpy()[keep], gp=d["_pid"].to_numpy()[keep])
def version_mask(M, people, ref, minp=MIN_PEOPLE, max_bin=MAX_BIN, split=False):
    """Boolean mask over all people of the table (global person numbers) for a version of 12f. 'all': everybody; 'calls2' / 'calls3p': exactly 2 calls /
    3 or more calls in the table (all stretches); 'balanced': at least one stretch with a defined own pattern in every bin of the reference feature's
    table (the common stretch table; own pattern defined = the person has another call with stretches). People are removed after the z-scores and own
    patterns are computed."""
    n = int(M["_pid"].max()) + 1
    if people == "all":
        return np.ones(n, bool)
    if people in ("calls2", "calls3p"):
        calls = M.group_by("_pid").agg(pl.col("conv").n_unique().alias("n")).sort("_pid")
        c = np.zeros(n, int)
        c[calls["_pid"].to_numpy()] = calls["n"].to_numpy()
        return c == 2 if people == "calls2" else c >= 3
    if people == "balanced":
        P = _prep(M, ref, minp, max_bin, split)
        W, ok = P["W"], P["ok"]
        have = np.zeros((n, W["n_bins"]), bool)
        have[P["gp"][ok], W["bin"][ok]] = True
        return have.all(axis=1)
    raise ValueError(people)
# ------------------------------------------------------------------------------------------------ one feature of one version
class FeatRun:
    """Designs, point fit and replicate fits of one feature in one version. Same fits as `exp2_minutes.analyze_full`; people are numbered 0..n-1 within
    the version, `pick` (re-draw) and `keys` (shuffle) are given from outside so that several features can share them."""
    def __init__(self, M, f, mask, minp=MIN_PEOPLE, max_bin=MAX_BIN, topic=False, split=False, prep=None):
        import crossed_reml as cr
        self.f = f
        P = prep or _prep(M, f, minp, max_bin, split)
        W, sel = P["W"], P["ok"] & mask[P["gp"]]
        self.W = {k: (v[sel] if k in ROW_KEYS else v) for k, v in W.items()}
        self.y, self.own, self.mi = P["y"][sel], P["own"][sel], P["mi"][sel]
        self.cov = P["d"].select(se.TOPIC_COLS).to_numpy().astype(float)[P["keep"]][sel] if topic else None
        vidx = np.cumsum(mask) - 1
        self.n = int(mask.sum())
        self.lp = vidx[P["gp"][sel]]
        self.B = W["n_bins"]
        self.rows = [np.where(self.W["bin"] == b)[0] for b in range(self.B)]
        self.qmax = int(self.W["partner"].max()) + 1 if self.W["partner"].size else 0
        self.designs = [cr.Crossed(self.xmat(r), self.facs(r)) for r in self.rows]
        self.cr = cr
        t0 = time.time()
        fits = [d.fit(self.y[r]) for d, r in zip(self.designs, self.rows)]
        self.t_point = time.time() - t0
        self.beta = np.array([x["beta"][1] for x in fits])
        self.se = np.array([x["se"][1] for x in fits])
        self.th = [x["theta"] for x in fits]
        self.rise = e2.plateau_rise(self.beta, self.se)[1]
        self.plateau = e2.plateau_rise(self.beta, self.se)[0]
        self.call = self.W["call"]
        self.order = np.argsort(self.call, kind="stable")
        self.prow = [np.argsort(self.lp[r], kind="stable") for r in self.rows]
        self.pst = [np.searchsorted(self.lp[r][o], np.arange(self.n)) for r, o in zip(self.rows, self.prow)]
        self.pln = [np.bincount(self.lp[r], minlength=self.n) for r in self.rows]
        self.people_bin = [int(np.unique(self.lp[r]).size) for r in self.rows]
        self.stretches_bin = [int(r.size) for r in self.rows]
    def xmat(self, r):
        return np.column_stack([np.ones(r.size), self.own[r]] + ([] if self.cov is None else [self.cov[r]]))
    def facs(self, r, person=None, partner=None):
        return [self.lp[r] if person is None else person, self.W["partner"][r] if partner is None else partner, self.W["conv"][r]]
    def _curve(self, y):
        beta, se_ = np.empty(self.B), np.empty(self.B)
        for b, (d, r, t) in enumerate(zip(self.designs, self.rows, self.th)):
            fit = d.fit(y[r], start=t)
            beta[b], se_[b] = fit["beta"][1], fit["se"][1]
        return beta, se_
    def shuffled(self, keys):
        """One shared shuffle: inside each call the stretches of this feature (in stretch order) take the values in the order of the shared keys
        (keys = one random number per row of the stretch table). Returns (beta per bin, rise)."""
        kf = keys[self.mi]
        perm = np.lexsort((kf[self.order], self.call[self.order]))
        ys = np.empty_like(self.y)
        ys[self.order] = self.y[self.order][perm]
        beta, se_ = self._curve(ys)
        return beta, e2.plateau_rise(beta, se_)[1]
    def redrawn(self, pick, copy):
        """One re-draw of people (pick = person number per slot, copy = copy number of each slot). Returns (beta per bin, rise, failed fits)."""
        beta, se_ = np.full(self.B, np.nan), np.full(self.B, np.nan)
        failed = 0
        for b, (r, o, st, ln, t) in enumerate(zip(self.rows, self.prow, self.pst, self.pln, self.th)):
            lens = ln[pick]
            tot = lens.sum()
            if tot < 10:
                continue
            idx = r[o][np.repeat(st[pick], lens) + (np.arange(tot) - np.repeat(np.cumsum(lens) - lens, lens))]
            newp = np.repeat(np.arange(self.n), lens)
            newq = self.W["partner"][idx] + np.repeat(copy, lens) * self.qmax
            try:
                fit = self.cr.Crossed(self.xmat(idx), self.facs(idx, newp, newq)).fit(self.y[idx], start=t)
            except (TypeError, np.linalg.LinAlgError):
                failed += 1
                continue
            beta[b], se_[b] = fit["beta"][1], fit["se"][1]
        rise = e2.plateau_rise(beta, se_)[1] if np.isfinite(beta).all() else np.nan
        return beta, rise, failed
class Runner:
    """All features of one version."""
    def __init__(self, M, spec):
        self.spec = spec
        self.features = list(spec["features"])
        minp, mb, split = spec.get("minp", MIN_PEOPLE), spec.get("max_bin", MAX_BIN), spec.get("split", False)
        self.n_master = M.height
        ref = spec.get("ref", "i_rate")
        self.mask = version_mask(M, spec["people"], ref, minp, mb, split)
        self.feats = [FeatRun(M, f, self.mask, minp, mb, spec.get("topic", False), split) for f in self.features]
        Bs = {x.B for x in self.feats}
        if len(Bs) != 1:
            raise RuntimeError(f"features have different numbers of bins: {Bs}")
        self.B, self.n = Bs.pop(), self.feats[0].n
        # calls in which this feature lacks a stretch that the reference feature has (gaps change the shared shuffle there)
        refrun = self.feats[0] if self.features[0] == ref else FeatRun(M, ref, self.mask, minp, mb, False, split)
        self.gap_calls = []
        for x in self.feats:
            miss = np.setdiff1d(refrun.mi, x.mi)
            self.gap_calls.append(int(np.unique(refrun.call[np.isin(refrun.mi, miss)]).size) if miss.size else 0)
    def point(self):
        return (np.array([x.beta for x in self.feats]), np.array([x.se for x in self.feats]), np.array([x.rise for x in self.feats]))
    def shuffle_rep(self, rng):
        keys = rng.random(self.n_master)
        out = [x.shuffled(keys) for x in self.feats]
        return np.array([o[0] for o in out]), np.array([o[1] for o in out]), np.zeros(len(out), int)
    def redraw_rep(self, rng):
        pick = rng.integers(0, self.n, self.n)
        copy = e2.copy_number(pick, self.n)
        out = [x.redrawn(pick, copy) for x in self.feats]
        return np.array([o[0] for o in out]), np.array([o[1] for o in out]), np.array([o[2] for o in out])
# ------------------------------------------------------------------------------------------------ chunks and workers
def spec_id(spec):
    s = json.dumps({k: spec[k] for k in sorted(spec) if k not in ("seed_code",)}, sort_keys=True, default=str)
    return f"{spec['name']}_v{spec['vkey']}_{zlib.crc32(s.encode()):08x}"
_CACHE: dict = {}
def get_runner(spec):
    key = json.dumps(spec, sort_keys=True, default=str)
    if key not in _CACHE:
        _CACHE.clear()
        M = load_master(spec["table"], spec.get("topic", False), spec.get("topic_file"))   # topic_file: W11b (17ae) only
        _CACHE[key] = Runner(M, spec)
    return _CACHE[key]
def chunk_path(work, spec, kind, r0):
    return Path(work) / f"{spec_id(spec)}_k{kind}_{r0:06d}.npz"
def run_chunk(task):
    """Replicates r0..r1-1 of one kind (1 shuffle, 2 re-draw) of one version; saved to its chunk file. Seeds: SeedSequence([20270101, code, v, kind, r])."""
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    spec, kind, r0, r1, work = task
    path = chunk_path(work, spec, kind, r0)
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
def compute(specs_counts, work, nw=None, mn=None, log=print, chunk=CHUNK):
    """specs_counts: list of (spec, n_shuffle, n_redraw). Runs the missing chunks (parallel when nw > 1); returns nothing (read with `load_reps`)."""
    if nw is None:
        nw, mn = par.workers()
    Path(work).mkdir(parents=True, exist_ok=True)
    tasks = []
    for spec, ns, nb in specs_counts:
        for kind, n in ((2, nb), (1, ns)):
            for r0 in range(0, n, chunk):
                if not chunk_path(work, spec, kind, r0).exists():
                    tasks.append((spec, kind, r0, min(r0 + chunk, n), str(work)))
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
def load_reps(spec, kind, n, work):
    """(beta [n, nf, B], rise [n, nf], fails [n, nf], seconds) of replicates 0..n-1 (all chunk files of the version and kind, in order of r0)."""
    files = sorted(Path(work).glob(f"{spec_id(spec)}_k{kind}_*.npz"), key=lambda p: int(p.stem.rsplit("_", 1)[1]))
    parts = [np.load(p) for p in files]
    beta = np.concatenate([p["beta"] for p in parts])
    if beta.shape[0] < n:
        raise RuntimeError(f"only {beta.shape[0]} of {n} replicates of kind {kind} are cached for {spec_id(spec)}")
    first = int(files[0].stem.rsplit("_", 1)[1])
    if first != 0 or any(int(f.stem.rsplit("_", 1)[1]) != sum(p["beta"].shape[0] for p in parts[:i]) for i, f in enumerate(files)):
        raise RuntimeError("cached chunks are not contiguous from replicate 0")
    rise = np.concatenate([p["rise"] for p in parts])
    fails = np.concatenate([p["fails"] for p in parts])
    return beta[:n], rise[:n], fails[:n], float(sum(p["seconds"] for p in parts))
# ------------------------------------------------------------------------------------------------ statistics
def row_defs(features):
    """Rows of the tables: (row_type, name, member indices): the plain mean of the features present, each family, each feature."""
    out = [("mean_over_features", "all", list(range(len(features))))]
    for fam in FAMILIES:
        idx = [i for i, f in enumerate(features) if FAM_OF[f] == fam]
        if idx:
            out.append(("family", fam, idx))
    out += [("feature", f, [i]) for i, f in enumerate(features)]
    return out
def pct(x):
    x = x[np.isfinite(x)]
    return (float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))) if x.size else (np.nan, np.nan)
def p_up(sh, obs, n_total):
    """One-sided shuffle p = (1 + #{shuffled >= observed}) / (1 + number of shuffles run), as in the main run."""
    return (1 + int((sh[np.isfinite(sh)] >= obs).sum())) / (1 + n_total) if np.isfinite(obs) else np.nan
MULT = {"mean_over_features": 1, "family": 6, "feature": 16}
def summarize(features, point, shuf, boot, firsts, later_from, version):
    """Rows of G2, G3 and the rise (one per row definition and first-bin choice). point = (beta [nf,B], se, rise [nf]); shuf and boot = (beta [R,nf,B],
    rise [R,nf]). firsts = {first_minute_start: bin index}; later level = mean over bins later_from..B-1."""
    bp, _, rp = point
    sb, sr = shuf
    bb, br = boot
    rows = []
    for rt, name, idx in row_defs(features):
        agg = lambda a, ax: a[..., idx, :].mean(axis=-2) if ax == "beta" else a[..., idx].mean(axis=-1)
        P_b, S_b, B_b = agg(bp, "beta"), agg(sb, "beta"), agg(bb, "beta")
        P_r, S_r, B_r = agg(rp, "rise"), agg(sr, "rise"), agg(br, "rise")
        lat = lambda x: x[..., later_from:].mean(axis=-1)
        later_p, later_s, later_b = lat(P_b), lat(S_b), lat(B_b)
        rlo, rhi = pct(B_r)
        for fm, fi in firsts.items():
            f_p, f_s, f_b = P_b[fi], S_b[..., fi], B_b[..., fi]
            C_p, C_s, C_b = later_p - f_p, later_s - f_s, later_b - f_b
            ratio_b = f_b / later_b
            pos = np.isfinite(later_b)
            share_pos = float((later_b[pos] > 0.10).mean()) if pos.any() else np.nan
            defined = bool(rt != "feature" or (np.isfinite(share_pos) and share_pos >= 0.975))
            clo, chi = pct(C_b)
            qlo, qhi = pct(ratio_b)
            pC = p_up(C_s, C_p, sb.shape[0])
            prise = p_up(S_r, P_r, sb.shape[0])
            mult = MULT[rt]
            rows.append(dict(version=version, row_type=rt, name=name, first_minute_start=fm, n_features=len(idx),
                             n_boot_valid=int(np.isfinite(C_b).sum()), n_boot_total=int(C_b.size), n_shuffle_valid=int(np.isfinite(C_s).sum()),
                             beta_first=float(f_p), later_level=float(later_p), later_positive_share=share_pos, ratio_defined=defined,
                             ratio=float(f_p / later_p) if defined else np.nan, ratio_lo=qlo if defined else np.nan, ratio_hi=qhi if defined else np.nan,
                             ratio_lo_at_least_0_90=bool(defined and qlo >= 0.90), shortfall_consistent=(1 - qlo) if defined else np.nan,
                             contrast_C=float(C_p), C_lo=clo, C_hi=chi, C_hi_share_of_later=float(chi / later_p) if later_p > 0 else np.nan,
                             C_p_shuffle=pC, C_p_corrected=min(1.0, pC * mult), buildup_claimed=bool(clo > 0 and min(1.0, pC * mult) <= 0.05),
                             rise=float(P_r), rise_lo=rlo, rise_hi=rhi, rise_p_shuffle=prise, rise_p_corrected=min(1.0, prise * mult),
                             rise_boot_valid=int(np.isfinite(B_r).sum())))
    return rows
def series_rows(features, point, shuf, boot, runner_counts, version, minute_starts, series_extra=None):
    """G1: per row definition and bin, the match with its 95% percentile band from the re-draws, and the mean shuffled-order series."""
    bp = point[0]
    sb, bb = shuf[0], boot[0]
    rows = []
    for rt, name, idx in row_defs(features):
        P_b, S_b, B_b = bp[idx].mean(axis=0), sb[:, idx, :].mean(axis=1), bb[:, idx, :].mean(axis=1)
        for b in range(P_b.size):
            lo, hi = pct(B_b[:, b])
            ppl = min(runner_counts["people"][i][b] for i in idx)
            nst = min(runner_counts["stretches"][i][b] for i in idx)
            rows.append(dict(version=version, row_type=rt, name=name, curve="self_match", bin=b, minute_start=minute_starts[b], coefficient=float(P_b[b]),
                             lo=lo, hi=hi, people_min=ppl, stretches_min=nst, replicates_valid=int(np.isfinite(B_b[:, b]).sum())))
            sv = S_b[:, b]
            rows.append(dict(version=version, row_type=rt, name=name, curve="shuffled_order", bin=b, minute_start=minute_starts[b],
                             coefficient=float(np.nanmean(sv)) if np.isfinite(sv).any() else np.nan, lo=np.nan, hi=np.nan, people_min=ppl,
                             stretches_min=nst, replicates_valid=int(np.isfinite(sv).sum())))
    return rows
def write_csv(path, rows):
    cols = list(dict.fromkeys(c for r in rows for c in r))
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 8) if isinstance(v, float) else v) for k, v in r.items()})
# ------------------------------------------------------------------------------------------------ driver
def make_spec(vkey, features, table=MAIN_TABLE, **over):
    base = dict(name="G", vkey=vkey, features=list(features), table=str(table), people="all", topic=False, split=False, minp=MIN_PEOPLE, max_bin=MAX_BIN,
                ref="i_rate", seed_code=CODE_G)
    base.update(VERSIONS.get(vkey, {}))
    base.update(over)
    return base
def version_results(spec, n_shuffle, n_redraw, work):
    """Everything a version gives: point fits, replicates, counts. Needs the chunks to exist (run `compute` first)."""
    R = get_runner(spec)
    point = R.point()
    sh = load_reps(spec, 1, n_shuffle, work)
    bt = load_reps(spec, 2, n_redraw, work)
    counts = dict(people=[x.people_bin for x in R.feats], stretches=[x.stretches_bin for x in R.feats])
    return R, point, sh, bt, counts
def summaries_for(spec, n_shuffle, n_redraw, work, firsts=None, later_from=1, minute_starts=None):
    R, point, sh, bt, counts = version_results(spec, n_shuffle, n_redraw, work)
    firsts = firsts or {0.0: 0}
    ms = minute_starts or [3.0 * b for b in range(R.B)]
    rr = summarize(R.features, point, (sh[0], sh[1]), (bt[0], bt[1]), firsts, later_from, spec["vkey"])
    sr = series_rows(R.features, point, sh, bt, counts, spec["vkey"], ms)
    cr_ = []
    for i, f in enumerate(R.features):
        cr_.append(dict(version=spec["vkey"], feature=f, people=R.n, stretches=int(sum(R.feats[i].stretches_bin)), bins=R.B,
                        stretches_bin0=R.feats[i].stretches_bin[0], people_bin0=R.feats[i].people_bin[0], calls_with_gap_in_shared_shuffle=R.gap_calls[i],
                        shuffle_replicates=n_shuffle, redraw_replicates=n_redraw, redraws_dropped_for_feature=int((~np.isfinite(bt[1][:, i])).sum()),
                        redraws_dropped_for_any_feature=int((~np.isfinite(bt[1]).all(axis=1)).sum()), failed_fits_in_redraws=int(bt[2][:, i].sum()),
                        shuffles_dropped_for_feature=int((~np.isfinite(sh[1][:, i])).sum()), seconds_shuffles_total=sh[3], seconds_redraws_total=bt[3]))
    return R, point, sh, bt, rr, sr, cr_
def validation_rows(features, point, sh, bt, n_shuffle, work_curves=None):
    """Compare the per-feature point rise, interval and shuffle p of the joint run with outputs/tables/exp2_summary.csv (main, self_match)."""
    main = {r["feature"]: r for r in csv.DictReader(open(ROOT / "outputs/tables/exp2_summary.csv")) if r["curve"] == "self_match" and r["variant"] == "main"
            and r["corpus"] == "candor" and r["subset"] == "all"}
    curves = {}
    for r in csv.DictReader(open(ROOT / "outputs/tables/exp2_curves.csv")):
        if r["curve"] == "self_match" and r["variant"] == "main" and r["corpus"] == "candor" and r["subset"] == "all":
            curves.setdefault(r["feature"], {})[int(r["bin"])] = float(r["coefficient"])
    rows = []
    for i, f in enumerate(features):
        m = main[f]
        rise, lo, hi, p = (float(m[k]) for k in ("rise", "rise_lo", "rise_hi", "p_shuffle"))
        gl, gh = pct(bt[1][:, i])
        gp = p_up(sh[1][:, i], point[2][i], n_shuffle)
        width = hi - lo
        ptol = 3 * np.sqrt(2 * p * (1 - p) / (1 + n_shuffle)) + 0.002
        cdiff = max(abs(point[0][i][b] - curves[f][b]) for b in curves[f]) if f in curves else np.nan
        ok_pt = bool(abs(point[2][i] - rise) <= 1e-6)
        ok_lo, ok_hi = bool(abs(gl - lo) <= 0.10 * width), bool(abs(gh - hi) <= 0.10 * width)
        ok_p = bool(abs(gp - p) <= ptol)
        rows.append(dict(feature=f, required=f in REQUIRED, rise_joint=float(point[2][i]), rise_main=rise, rise_diff=float(point[2][i] - rise),
                         curve_max_abs_diff=float(cdiff), lo_joint=gl, lo_main=lo, lo_diff=gl - lo, hi_joint=gh, hi_main=hi, hi_diff=gh - hi,
                         interval_width_main=width, p_joint=gp, p_main=p, p_diff=gp - p, p_tolerance=float(ptol), ok_point=ok_pt, ok_lo=ok_lo, ok_hi=ok_hi,
                         ok_p=ok_p, ok_all=bool(ok_pt and ok_lo and ok_hi and ok_p)))
    return rows
def add_manifest(out, entry):
    path = Path(out) / "followups_manifest.json"
    cur = json.loads(path.read_text()) if path.exists() else []
    cur = [c for c in cur if c.get("step") != entry["step"]] + [entry]
    path.write_text(json.dumps(cur, indent=1, default=str))
def versions_info():
    import numpy, scipy, sksparse
    return dict(python=sys.version.split()[0], numpy=numpy.__version__, scipy=scipy.__version__, polars=pl.__version__)
def code_hashes(extra=()):
    import hashlib
    return {p: hashlib.sha256((HERE / p).read_bytes()).hexdigest()[:12] for p in ("followup_g.py", "exp2_minutes.py", "crossed_reml.py", "study_exps.py") + tuple(extra)}
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["validate", "run", "exact"])
    ap.add_argument("--versions", type=int, nargs="*", default=[0, 1, 2, 3, 4])
    ap.add_argument("--features", nargs="*", default=FEATURES)
    ap.add_argument("--shuffles", type=int, default=1000)
    ap.add_argument("--redraws", type=int, default=1000)
    ap.add_argument("--exact-shuffles", type=int, default=10000)
    ap.add_argument("--table", default=str(MAIN_TABLE))
    ap.add_argument("--work", default=str(WORK))
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--chunk", type=int, default=CHUNK)
    a = ap.parse_args(argv)
    if os.environ.get("STUDY1_MAIN_RUN") != "1":
        sys.exit("set STUDY1_MAIN_RUN=1 (the main-cohort tables are read)")
    nw, mn = par.workers()
    if a.workers:
        nw = min(nw, a.workers)
    out, work = Path(a.out), Path(a.work)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    log = lambda s: print(time.strftime("%H:%M:%S"), s, flush=True)
    if a.mode == "validate":
        spec = make_spec(0, a.features, a.table)
        compute([(spec, a.shuffles, a.redraws)], work, nw, mn, log, a.chunk)
        R, point, sh, bt, counts = version_results(spec, a.shuffles, a.redraws, work)
        rows = validation_rows(R.features, point, sh, bt, a.shuffles)
        write_csv(out / "followup_G_validation.csv", rows)
        bad = [r["feature"] for r in rows if r["required"] and not r["ok_all"]]
        log(f"validation: {sum(r['ok_all'] for r in rows)}/{len(rows)} features within tolerance; required failing: {bad}")
        sys.exit(2 if bad else 0)
    if a.mode == "run":
        specs = [make_spec(v, a.features, a.table) for v in a.versions]
        compute([(s, a.shuffles, a.redraws) for s in specs], work, nw, mn, log, a.chunk)
        rr, sr, cr_ = [], [], []
        for s in specs:
            R, point, sh, bt, r1, r2, r3 = summaries_for(s, a.shuffles, a.redraws, work)
            rr += r1; sr += r2; cr_ += r3
        write_csv(out / "followup_G_ratio_contrast.csv", rr)
        write_csv(out / "followup_G_series.csv", sr)
        write_csv(out / "followup_G_counts.csv", cr_)
        write_csv(out / "followup_G_people_by_bin_balanced.csv", balanced_counts(a.table, a.features)) if 1 in a.versions else None
        add_manifest(out, dict(step="12f G (versions %s)" % a.versions, shuffles=a.shuffles, redraws=a.redraws, workers=nw, seed=f"SeedSequence([{SEED0}, {CODE_G}, v, kind, r])",
                               runtime_seconds=round(time.time() - t0), versions=versions_info(), code_hashes=code_hashes(), label="added after the main results"))
        log("tables written")
    if a.mode == "exact":
        todo = []
        for vkey, (f, topic) in EXACT.items():
            todo.append((make_spec(vkey, [f], a.table, people="all", topic=topic), a.exact_shuffles, a.redraws))
        compute(todo, work, nw, mn, log, a.chunk)
        rows = []
        for (spec, ns, nb), (vkey, (f, topic)) in zip(todo, EXACT.items()):
            R, point, sh, bt, counts = version_results(spec, ns, nb, work)
            lo, hi = pct(bt[1][:, 0])
            p = p_up(sh[1][:, 0], point[2][0], ns)
            rows.append(dict(version=vkey, feature=f, topic_fixed=topic, shuffles=ns, redraws=nb, rise=float(point[2][0]), rise_lo=lo, rise_hi=hi,
                             p_shuffle=p, p_resolution=1 / (1 + ns), p_times_16=min(1.0, 16 * p), redraws_dropped=int((~np.isfinite(bt[1][:, 0])).sum())))
        write_csv(out / "followup_G_exact_p.csv", rows)
        add_manifest(out, dict(step="12f G6 exact p", shuffles=a.exact_shuffles, redraws=a.redraws, workers=nw, runtime_seconds=round(time.time() - t0),
                               versions=versions_info(), code_hashes=code_hashes(), label="added after the main results"))
        log("exact p written")
def balanced_counts(table, features):
    """People per bin with a value for each feature inside the balanced panel (plan G4)."""
    spec = make_spec(1, features, table)
    R = get_runner(spec)
    return [dict(feature=f, bin=b, people=x.people_bin[b], stretches=x.stretches_bin[b]) for f, x in zip(R.features, R.feats) for b in range(R.B)]
if __name__ == "__main__":
    main()
