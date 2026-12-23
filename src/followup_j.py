"""Follow-up J (research plan 12i): reliability of a person's own pattern by amount of speech and number of calls, standard error of measurement (SEM) and
minimal detectable change (MDC) for one person. Generalizability form from crossed variance components, checked against empirical subsampling.
Stages (each resumable; one checkpoint file per unit under --work):
  points      one crossed REML fit per corpus, subset, window size (250 and 500 words), feature (J1)
  validate    the 500-word point components against outputs/tables/exp1_trait_state.csv, second amendment of 3 Dec 2026: the
              REML deviance within 0.1 of the Experiment 1 solution (gate; component flags are information; stop and report if it fails); fits use the tight optimiser (src/followup_jn_common.py)
  redraws     --redraws person re-draws (default 1,000), one draw shared by all features, refit of every unit, chunks of 25 re-draws
  empirical   J4: parallel forms from 2k calls of re-drawn people (--redraws re-draws), cells k in 1..3 and n in the grid
  tables      followup_J_*.csv
Codes: corpus 0 candor, 1 sporc; subset 0 all, 1 solo, 2 guest; feature = index 0..15 in the order of FAMILY in src/followup_d.py (SPoRC 0..11), 99 = profile;
  variance code 0 person, 1 partner, 2 conversation (person-call), 3 window; n = windows of 250 own words; k = calls (candor) or episodes (sporc);
  unit codes: raw = feature units, z = window-level standard deviations (total variance of one 250-word window = 1), bp = between-person standard deviations.
  threshold -1 = not reached in the grid.
Seeds: SeedSequence([20270101, 74, c, kind, r]); kind 0 point, 1 components re-draw, 2 empirical-check re-draw; profile distance limit [20270101, 74, 99].
Usage: STUDY1_MAIN_RUN=1 .venv/bin/python src/followup_j.py {points|validate|redraws|empirical|tables|all} [--redraws N] [--work DIR] [--out DIR]
"""
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path
import numpy as np
import polars as pl
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import followup_jn_common as C  # noqa: E402
import study_exps as se  # noqa: E402
Z95 = 1.959963984540054
LEVELS = [0.70, 0.80, 0.90]
EMP_KS = [1, 2, 3]
MIN_EMP_PEOPLE = 20
CHUNK = 25
LIMIT_DRAWS = 200_000
LIMIT_DRAWS_REDRAW = 20_000           # draws per re-draw for the interval of the distance limit (the point value uses LIMIT_DRAWS)
MINUTES_GRID = [3, 10, 30]
SIZES = (250, 500)
class ValidationFailed(RuntimeError):
    pass
# ------------------------------------------------------------------------------------------------ J1: one unit = corpus, subset, size, feature
class Unit:
    """Arrays of one feature for the crossed fit, built as Experiment 1 builds them (study_exps.exp1_task)."""
    def __init__(self, df, corpus, subset, f, size, people):
        pc, sc, dc = ("person", "conv", "day") if corpus == "candor" else ("host", "episode", "day")
        d = df.filter((pl.col("size") == size) & pl.col(f).is_not_null() & pl.col(f).is_not_nan())
        self.corpus, self.ok = corpus, False
        if corpus == "sporc":
            d = d.filter(pl.col("etype").is_in(["solo", "guest"] if subset == "all" else [subset]))
        if d.height == 0:
            return
        sess = d.select(pc, sc, dc).unique().sort(pc, dc, sc).with_columns(pl.int_range(pl.len()).alias("sid"))
        d = d.join(sess.select(pc, sc, "sid"), on=[pc, sc]).sort("sid", "k")
        owner_s = se.codes(sess[pc].to_numpy())
        if owner_s.max() + 1 < 5 or sess.height < 15:
            return
        self.ok = True
        y = d[f].to_numpy().astype(float)
        sid = d["sid"].to_numpy()
        pid = se.codes(d[pc].to_numpy())
        day = sess[dc].to_numpy().astype(float)
        convn = se.rank_in_person(owner_s, day, np.arange(owner_s.size))
        self.people, self.sessions, self.windows = int(owner_s.max() + 1), int(sess.height), int(y.size)
        self.gid = np.searchsorted(people, np.unique(sess[pc].to_numpy().astype(str)))        # global person number of each local person
        self.P_global = people.size
        Z = np.column_stack([np.ones(owner_s.size), se.zs(convn), se.zs(day)])
        if corpus == "candor":
            import exp1_partner as xp
            self.partner = se.codes(d["partner"].to_numpy().astype(str))
            self.y, _, _, _, self.X = xp.design(pid, self.partner, sid, convn[sid], day[sid], y)
            self.pid, self.sid = pid, sid
            self.xp = xp
        else:
            import exp1_variance as ev
            self.n, self.S, self.Q, self.owner = ev.session_stats(y, pid, sid)
            self.Z = Z
        self.theta = None
    # point fit --------------------------------------------------------------------------------------------------
    def theta_of(self, comps):
        """Start value of the optimiser for components (person, partner, conversation, window): relative scales for CANDOR, raw (person, session, window) for SPoRC."""
        c = np.asarray(comps, float)
        if not np.all(np.isfinite(c)):
            return None
        if self.corpus == "candor":
            return np.sqrt(np.maximum(c[:3], 0) / max(c[3], 1e-300))
        return np.array([c[0], c[2], c[3]])
    def point(self, exp1_comps=None):
        """Point fit with the tight optimiser (plan 12i, amendment): starts = the Experiment 1 solution when given, 0.5 and 2.0; lowest deviance kept."""
        ref = None if exp1_comps is None else self.theta_of(exp1_comps)
        if self.corpus == "candor":
            f = C.fit_rows_tight(self.y, self.pid, self.partner, self.sid, self.X, starts=[ref])
            self.theta, self.dev = f["theta"], f["deviance"]
            return np.array([f["vp"], f["vq"], f["vs"], f["ve"]]), bool(f["converged"]), bool(f["boundary"])
        f = C.fit_reml_x_tight(self.n, self.S, self.Q, self.owner, self.Z, starts=[ref])
        self.theta, self.dev = (f["sp"], f["ss"], f["se"]), f["deviance"]
        return np.array([f["sp"], 0.0, f["ss"], f["se"]]), bool(f["converged"]), bool(f["boundary"])
    def set_start(self, comps):
        """Warm start of the re-draws = the stored point fit."""
        self.theta = self.theta_of(comps)
    def deviance_at(self, comps):
        """Deviance of the point-fit model at given components (same scale as the deviance of point())."""
        if self.corpus == "candor":
            th = self.theta_of(comps)
            return C.crossed_deviance_at(self.X, [self.pid, self.partner, self.sid], self.y, th)
        return C.sporc_deviance_at(self.n, self.S, self.Q, self.owner, self.Z, self.theta_of(comps))
    def redraw(self, pick, copyno):
        """Components of one re-draw (4 values; NaN when the fit failed). pick and copyno are over the global people."""
        loc = np.full(self.P_global, -1)
        loc[self.gid] = np.arange(self.gid.size)
        sl = loc[pick]
        keep = sl >= 0
        slots, cp = sl[keep], copyno[keep]
        try:
            if self.corpus == "candor":
                ln = np.bincount(self.pid, minlength=self.people)
                st = np.cumsum(ln) - ln
                lens = ln[slots]
                tot = int(lens.sum())
                idx = np.repeat(st[slots], lens) + (np.arange(tot) - np.repeat(np.cumsum(lens) - lens, lens))
                newp = np.repeat(np.arange(slots.size), lens)
                newc = self.sid[idx] + newp * (int(self.sid.max()) + 1)
                newq = self.partner[idx] + np.repeat(cp, lens) * (int(self.partner.max()) + 1)
                f = C.fit_rows_tight(self.y[idx], newp, newq, newc, self.X[idx], starts=[self.theta])
                return np.array([f["vp"], f["vq"], f["vs"], f["ve"]])
            ln = np.bincount(self.owner, minlength=self.people)
            st = np.cumsum(ln) - ln
            lens = ln[slots]
            tot = int(lens.sum())
            idx = np.repeat(st[slots], lens) + (np.arange(tot) - np.repeat(np.cumsum(lens) - lens, lens))
            f = C.fit_reml_x_tight(self.n[idx], self.S[idx], self.Q[idx], np.repeat(np.arange(slots.size), lens), self.Z[idx], starts=[self.theta], check=False)
            return np.array([f["sp"], 0.0, f["ss"], f["se"]])
        except Exception:
            return np.full(4, np.nan)
def unit_key(corpus, subset, size, fi):
    return f"{C.corpus_code(corpus)}_{C.SUBSET_CODE[subset]}_{size}_{fi}"
def all_units(data, features=None, sizes=SIZES):
    """[(corpus, subset, size, feature index, feature)] in a fixed order."""
    out = []
    for corpus in C.CORPORA:
        if corpus not in data:
            continue
        for subset in C.SUBSETS[corpus]:
            for size in sizes:
                for fi, f in enumerate(C.features_of(corpus)):
                    if features is None or f in features:
                        out.append((corpus, subset, size, fi, f))
    return out
def exp1_lookup(exp1_rows):
    """(corpus, subset, feature) -> row of the 500-word Experiment 1 components."""
    return {(r["corpus"], r["subset"], r["feature"]): r for r in (exp1_rows or []) if int(float(r["window_words"])) == 500}
EXP1_COLS = ["var_person", "var_partner", "var_conversation", "var_window"]
def exp1_comps(ex, corpus, subset, f):
    """Stored Experiment 1 components (person, partner, conversation, window) of a 500-word unit; None when absent."""
    r = ex.get((corpus, subset, f))
    if r is None:
        return None
    try:
        return np.array([float(r[c]) if r.get(c) not in ("", None) else 0.0 for c in EXP1_COLS])
    except (KeyError, ValueError):
        return None
def run_points(data, ck, features=None, sizes=SIZES, exp1_rows=None, log=print):
    cache = {}
    ex = exp1_lookup(exp1_rows)
    for corpus, subset, size, fi, f in all_units(data, features, sizes):
        name = "pt_" + unit_key(corpus, subset, size, fi)
        if ck.has(name):
            continue
        people = cache.setdefault(corpus, C.global_people(data[corpus], corpus))
        U = Unit(data[corpus], corpus, subset, f, size, people)
        if not U.ok:
            ck.save(name, comps=np.full(4, np.nan), info=np.array([0, 0, 0, 0, 0]))
            continue
        comps, conv, bnd = U.point(exp1_comps(ex, corpus, subset, f) if size == 500 else None)
        ck.save(name, comps=comps, info=np.array([1, U.people, U.sessions, U.windows, int(conv) + 2 * int(bnd)]), dev=np.array([U.dev]))
        log(f"point {name}")
_W = {}                       # per-process state of a worker: data, people, checkpoint store, last unit
def _init_worker(data, work):
    _W.clear()
    _W.update(data=data, people={c: C.global_people(data[c], c) for c in data if c in C.CORPORA}, ck=C.Ckpt(work), unit=(None, None), emp=(None, None))
def _redraw_chunk(task):
    """One checkpoint file rd_<unit>_<a>_<b>: re-draws a to b-1 of one unit. Same seeds and same start (the stored point fit) whatever the process."""
    corpus, subset, size, fi, f, a, b = task
    data, people, ck = _W["data"], _W["people"], _W["ck"]
    key = unit_key(corpus, subset, size, fi)
    name = f"rd_{key}_{a}_{b}"
    if ck.has(name):
        return name
    if _W["unit"][0] != key:
        U = Unit(data[corpus], corpus, subset, f, size, people[corpus])
        U.set_start(ck.load("pt_" + key)["comps"])
        _W["unit"] = (key, U)
    U = _W["unit"][1]
    P = people[corpus].size
    out = np.full((b - a, 4), np.nan)
    for r in range(a, b):
        rng = C.seed_rng("J", C.corpus_code(corpus), 1, r)
        pick, copyno = C.draw_pick(rng, P)
        out[r - a] = U.redraw(pick, copyno)
    ck.save(name, comps=out)
    return name
def run_redraws(data, ck, redraws, features=None, sizes=SIZES, chunk=CHUNK, log=print, workers=1):
    """Components of re-draws; one checkpoint per unit and chunk of re-draws. The re-draw r is identical for every unit (shared draw).
    workers > 1: the (unit, chunk) tasks run over a spawn pool; the checkpoints are the same files with the same values."""
    tasks = []
    for corpus, subset, size, fi, f in all_units(data, features, sizes):
        key = unit_key(corpus, subset, size, fi)
        if not ck.load("pt_" + key)["info"][0]:
            continue
        for a, b in C.chunks(redraws, chunk):
            if not ck.has(f"rd_{key}_{a}_{b}"):
                tasks.append((corpus, subset, size, fi, f, a, b))
    C.run_pool(_redraw_chunk, tasks, workers, _init_worker, (data, str(ck.root)), log, "redraws chunks")
def load_comps(ck, corpus, subset, size, fi, redraws):
    """(1 + redraws, 4) array: row 0 the point fit. None when the unit has no fit."""
    key = unit_key(corpus, subset, size, fi)
    pt = ck.load("pt_" + key)
    if not pt["info"][0]:
        return None, pt["info"]
    parts = [pt["comps"][None, :]]
    for a, b in C.chunks(redraws, CHUNK):
        name = f"rd_{key}_{a}_{b}"
        parts.append(ck.load(name)["comps"] if ck.has(name) else np.full((b - a, 4), np.nan))
    return np.vstack(parts), pt["info"]
# ------------------------------------------------------------------------------------------------ validation against Experiment 1
DEV_TOL = 0.1                  # two fits agree when their REML deviances are within this ...
REL_TOL = 1e-4                 # information flag: a component agrees if its relative difference is at most this ...
ABS_TOL = 2e-7                 # ... or its absolute difference is at most this (8-decimal rounding of the stored table); not gating
ROUND_BOUND = ABS_TOL
def validate(ck, data, exp1_rows, features=None, tol=REL_TOL, dev_tol=DEV_TOL, abs_tol=ABS_TOL):
    """Rows of followup_J_validation.csv (second amendment, plan 12i). Gate (primary): per feature unit, the deviance of the tight refit and the deviance at the stored
    Experiment 1 components differ by at most dev_tol. The component flag `passed` (relative difference <= tol OR absolute difference <= abs_tol) is information, not gating.
    Returns (rows, number of failed units); a missing Experiment 1 row or an unfitted unit counts as failed."""
    ex = exp1_lookup(exp1_rows)
    people = {c: C.global_people(data[c], c) for c in data if c in C.CORPORA}
    rows, bad = [], 0
    nan = float("nan")
    for corpus, subset, size, fi, f in all_units(data, features, (500,)):
        pt = ck.load("pt_" + unit_key(corpus, subset, size, fi))
        ref = exp1_comps(ex, corpus, subset, f)
        if ref is None or not pt["info"][0]:
            rows.append(dict(corpus=C.corpus_code(corpus), subset=C.SUBSET_CODE[subset], feature=fi, variance=-1, value_j=nan, value_exp1=nan, difference=nan,
                             relative_difference=nan, bound=nan, deviance_j=nan, deviance_at_exp1=nan, deviance_difference=nan, passed=0))
            bad += 1
            continue
        U = Unit(data[corpus], corpus, subset, f, size, people[corpus])
        dev_j = float(pt["dev"][0]) if "dev" in pt else nan
        dev_ref = U.deviance_at(ref) if U.ok else nan
        dd = abs(dev_j - dev_ref)
        dev_ok = bool(np.isfinite(dd) and dd <= dev_tol)
        bad += 0 if dev_ok else 1
        r = ex[(corpus, subset, f)]
        for vi, col in enumerate(EXP1_COLS):
            if col not in r or r[col] in ("", None):
                continue
            val, refv = float(pt["comps"][vi]), float(r[col])
            diff = abs(val - refv)
            bound = max(tol * abs(refv), abs_tol)
            ok = int(diff <= bound)
            rows.append(dict(corpus=C.corpus_code(corpus), subset=C.SUBSET_CODE[subset], feature=fi, variance=vi, value_j=val, value_exp1=refv, difference=diff,
                             relative_difference=diff / max(abs(refv), 1e-12), bound=bound, deviance_j=dev_j, deviance_at_exp1=dev_ref, deviance_difference=dd, passed=ok))
    return rows, bad
# ------------------------------------------------------------------------------------------------ J2 and J3: analytic quantities
def error_variance(comp, k, n):
    """E(k, n) = s_c / k + s_e / (k n), s_c = partner + conversation variance (comp[..., 1] + comp[..., 2]; SPoRC partner = 0), s_e = window variance."""
    return (comp[..., 1] + comp[..., 2]) / k + comp[..., 3] / (k * n)
def feature_quantities(comp, k, n):
    """Per row of comp (R, 4): reliability, SEM and MDC in raw, z and between-person units."""
    vp, tot = comp[..., 0], comp.sum(-1)
    E = error_variance(comp, k, n)
    sem = np.sqrt(E)
    with np.errstate(invalid="ignore", divide="ignore"):
        rel = vp / (vp + E)
        sd_p = np.sqrt(np.where(vp > 0, vp, np.nan))
        out = dict(reliability=rel, sem_raw=sem, sem_z=sem / np.sqrt(tot), sem_bp=sem / sd_p)
    mdc = Z95 * np.sqrt(2.0) * sem
    out.update(mdc_raw=mdc, mdc_z=mdc / np.sqrt(tot), mdc_bp=mdc / sd_p)
    return out
def limit_draws(F, n_draws=LIMIT_DRAWS):
    """Squared standard normal draws for the distance limit, (n_draws, F), the same stream for every cell (SeedSequence([20270101, 74, 99]))."""
    rng = np.random.default_rng(np.random.SeedSequence([C.SEED0, C.CODES["J"], 99]))
    return rng.standard_normal((n_draws, F)) ** 2
def distance_limit(Z2, E_z):
    """95th percentile of the Euclidean norm of a vector with element j normal of variance 2 E_j. E_z (F, cells); returns (cells,)."""
    return np.sqrt(np.percentile(Z2 @ (2.0 * E_z), 95, axis=0))
def profile_quantities(comps, cells, Z2_full=None, Z2_redraw=None):
    """comps (F, R, 4) in raw units, row 0 the point; cells = [(k, n)]. Returns dict of arrays (R, cells). Replicates with a missing feature are NaN.
    Z2_full: draws for the point row; Z2_redraw: draws for the other rows."""
    F, R, _ = comps.shape
    tot = comps.sum(-1)                                                     # (F, R)
    bad = ~np.isfinite(comps).all(axis=(0, 2))                              # replicate with any failed feature
    vp_z = comps[..., 0] / tot
    out = {k: np.full((R, len(cells)), np.nan) for k in ("reliability", "sem", "sem_per_feature", "mdc_average", "mdc_limit", "mean_feature_reliability")}
    Ez = np.stack([error_variance(comps, k, n) / tot for k, n in cells], axis=-1)       # (F, R, cells)
    with np.errstate(invalid="ignore", divide="ignore"):
        out["reliability"] = vp_z.sum(0)[:, None] / (vp_z.sum(0)[:, None] + Ez.sum(0))
        out["sem"] = np.sqrt(Ez.sum(0))
        out["sem_per_feature"] = np.sqrt(Ez).mean(0)
        out["mdc_average"] = Z95 * np.sqrt(2.0) * out["sem"] / np.sqrt(F)
        out["mean_feature_reliability"] = (vp_z[:, :, None] / (vp_z[:, :, None] + Ez)).mean(0)
    Z2f = limit_draws(F, LIMIT_DRAWS) if Z2_full is None else Z2_full
    Z2r = Z2f[:LIMIT_DRAWS_REDRAW] if Z2_redraw is None else Z2_redraw
    lim = np.full((R, len(cells)), np.nan)
    for r in range(R):
        if not bad[r]:
            lim[r] = distance_limit(Z2f if r == 0 else Z2r, Ez[:, r, :])
    out["mdc_limit"] = lim
    for k in out:
        out[k][bad] = np.nan
    return out
def cell_row(vals, interval=True):
    """value (row 0) and the percentile interval of the other rows."""
    lo, hi = C.pct_interval(vals[1:]) if interval else (float("nan"), float("nan"))
    return float(vals[0]), lo, hi
def minutes_per_word_window(df, corpus):
    return C.words_per_minute(df, corpus)
# ------------------------------------------------------------------------------------------------ J4: empirical check
def forms(M, mask, k, first, runlen, slot):
    """Parallel forms A and B (kept slots x columns) from the mean of the first n windows of k calls each, and the boolean `keep` over slots. M (rows, cols)
    values, mask (rows,) eligible calls; rows are ordered by slot then random key."""
    m = mask.astype(int)
    cs = np.cumsum(m)
    base = cs[first] - m[first]
    rank = cs - 1 - np.repeat(base, runlen)
    nel = np.add.reduceat(m, first)
    selA = mask & (rank < k)
    selB = mask & (rank >= k) & (rank < 2 * k)
    A = np.add.reduceat(np.where(selA[:, None], M, 0.0), first, axis=0) / k
    B = np.add.reduceat(np.where(selB[:, None], M, 0.0), first, axis=0) / k
    keep = nel >= 2 * k
    return A[keep], B[keep], keep
def form_stats(A, B, F_profile=None):
    """Reliability, SEM, MDC from forms (people x columns). One column = a feature; several columns = the profile (trace form, SEM_P, MDC as J3 (i))."""
    n = A.shape[0]
    if n < 3:
        return float("nan"), float("nan"), float("nan"), n
    Ac, Bc = A - A.mean(0), B - B.mean(0)
    cov = (Ac * Bc).sum() / (n - 1)
    va, vb = (Ac ** 2).sum() / (n - 1), (Bc ** 2).sum() / (n - 1)
    if va + vb <= 0:
        return float("nan"), float("nan"), float("nan"), n
    d = A - B
    sem = float(np.sqrt(((d - d.mean(0)) ** 2).sum() / (n - 1) / 2.0))
    mdc = Z95 * np.sqrt(2.0) * sem / (np.sqrt(A.shape[1]) if F_profile else 1.0)
    return float(cov / (0.5 * (va + vb))), sem, float(mdc), n
def empirical_replicate(Cl, sd, pick, copyno, rng, ns=C.NS, ks=EMP_KS):
    """All cells of one re-draw (or the point sample): array (cells, 4) = reliability, SEM, MDC, people; cells ordered feature (0..F-1 then profile), k, n.
    sd: total standard deviation of one 250-word window per feature (z units for the profile; features stay raw)."""
    F = len(Cl.features)
    idx, slot, _ = C.expand_redraw(Cl.person, Cl.n_people_all, pick, copyno)
    key = rng.random(idx.size)
    order = np.lexsort((key, slot))
    idx, slot = idx[order], slot[order]
    first = np.r_[0, np.flatnonzero(np.diff(slot)) + 1]
    runlen = np.diff(np.r_[first, slot.size])
    out = []
    per = {}
    for n in ns:
        Mn = Cl.M[idx, :, n - 1]
        fin = np.isfinite(Mn)
        Mz = np.where(fin, Mn / sd, 0.0)
        Mr = np.where(fin, Mn, 0.0)
        for k in ks:
            for f in range(F):
                A, B, _ = forms(Mr[:, [f]], fin[:, f], k, first, runlen, slot)
                per[(f, k, n)] = form_stats(A, B)
            A, B, _ = forms(Mz, fin.all(1), k, first, runlen, slot)
            per[(C.PROFILE, k, n)] = form_stats(A, B, F_profile=True)
    for f in list(range(F)) + [C.PROFILE]:
        for k in ks:
            for n in ns:
                out.append(per[(f, k, n)])
    return np.array(out, float)
def _emp_calls(corpus, subset, feats, ns):
    """Calls object of one corpus and subset, cached in the process."""
    key = (corpus, subset)
    if _W["emp"][0] != key:
        _W["emp"] = (key, C.Calls(_W["data"][corpus], corpus, subset, feats, people=_W["people"][corpus], max_n=max(ns)))
    return _W["emp"][1]
def _emp_chunk(task):
    """One checkpoint file em_<corpus>_<subset>_pt (a = -1) or em_<corpus>_<subset>_<a>_<b>."""
    corpus, subset, feats, sd, a, b, ns, ks = task
    ck = _W["ck"]
    stem = f"em_{C.corpus_code(corpus)}_{C.SUBSET_CODE[subset]}"
    name = f"{stem}_pt" if a < 0 else f"{stem}_{a}_{b}"
    if ck.has(name):
        return name
    Cl = _emp_calls(corpus, subset, feats, ns)
    sd = np.asarray(sd, float)
    P = _W["people"][corpus].size
    if a < 0:
        rng = C.seed_rng("J", C.corpus_code(corpus), 0, 0)
        ck.save(name, cells=empirical_replicate(Cl, sd, np.arange(P), np.zeros(P, int), rng, ns, ks), calls=Cl.calls_per_person[None, :])
        return name
    res = []
    for r in range(a, b):
        rng = C.seed_rng("J", C.corpus_code(corpus), 2, r)
        pick, copyno = C.draw_pick(rng, P)
        res.append(empirical_replicate(Cl, sd, pick, copyno, rng, ns, ks))
    ck.save(name, cells=np.array(res))
    return name
def run_empirical(data, ck, redraws, sd_of, features=None, chunk=CHUNK, ns=C.NS, ks=EMP_KS, log=print, workers=1):
    """sd_of(corpus, subset) -> total sd per feature (point 250-word fit). One checkpoint per corpus, subset and chunk of re-draws; the point sample is chunk 'pt'."""
    tasks = []
    for corpus in C.CORPORA:
        if corpus not in data:
            continue
        feats = [f for f in C.features_of(corpus) if features is None or f in features]
        for subset in C.SUBSETS[corpus]:
            sd = sd_of(corpus, subset, feats)
            if sd is None:
                continue
            stem = f"em_{C.corpus_code(corpus)}_{C.SUBSET_CODE[subset]}"
            if not ck.has(f"{stem}_pt"):
                tasks.append((corpus, subset, feats, [float(x) for x in sd], -1, -1, list(ns), list(ks)))
            for a, b in C.chunks(redraws, chunk):
                if not ck.has(f"{stem}_{a}_{b}"):
                    tasks.append((corpus, subset, feats, [float(x) for x in sd], a, b, list(ns), list(ks)))
    C.run_pool(_emp_chunk, tasks, workers, _init_worker, (data, str(ck.root)), log, "empirical chunks")
# ------------------------------------------------------------------------------------------------ tables
def sd_from_points(ck):
    def f(corpus, subset, feats):
        out = []
        for fi, name in enumerate(C.features_of(corpus)):
            if name not in feats:
                continue
            k = "pt_" + unit_key(corpus, subset, 250, fi)
            if not ck.has(k) or not ck.load(k)["info"][0]:
                return None
            out.append(float(np.sqrt(ck.load(k)["comps"].sum())))
        return np.array(out)
    return f
def build_tables(data, ck, redraws, out, wpm, exp5_path=None, features=None, log=print, limit_full=LIMIT_DRAWS, limit_redraw=LIMIT_DRAWS_REDRAW):
    """Writes the followup_J_*.csv tables from the checkpoints. wpm = {corpus: median own words per minute}. Returns the list of written paths."""
    out = Path(out)
    comp_rows, grid_rows, prof_rows, mdcm_rows, emp_rows, thr_rows, cnt_rows = [], [], [], [], [], [], []
    summary = []
    grid_cells = [(k, n) for k in C.KS for n in C.NS]
    store = {}
    for corpus in C.CORPORA:
        if corpus not in data:
            continue
        cc = C.corpus_code(corpus)
        feats = [f for f in C.features_of(corpus) if features is None or f in features]
        idx_of = {f: C.features_of(corpus).index(f) for f in feats}
        for subset in C.SUBSETS[corpus]:
            sc = C.SUBSET_CODE[subset]
            for size in SIZES:
                for f in feats:
                    fi = idx_of[f]
                    comp, info = load_comps(ck, corpus, subset, size, fi, redraws)
                    if comp is None:
                        cnt_rows.append(dict(corpus=cc, subset=sc, window_words=size, feature=fi, fitted=0, redraws_requested=redraws, redraws_ok=0, people=0, calls=0, windows=0))
                        continue
                    row = dict(corpus=cc, subset=sc, window_words=size, feature=fi, people=int(info[1]), calls=int(info[2]), windows=int(info[3]),
                               converged=int(info[4] & 1), boundary=int((info[4] >> 1) & 1), redraws_ok=int(np.isfinite(comp[1:]).all(1).sum()))
                    for vi, nm in enumerate(["var_person", "var_partner", "var_conversation", "var_window"]):
                        v, lo, hi = cell_row(comp[:, vi])
                        row.update({nm: v, nm + "_lo": lo, nm + "_hi": hi})
                    tv, lo, hi = cell_row(comp.sum(1))
                    row.update(var_total=tv, var_total_lo=lo, var_total_hi=hi)
                    comp_rows.append(row)
                    cnt_rows.append(dict(corpus=cc, subset=sc, window_words=size, feature=fi, fitted=1 + row["redraws_ok"], redraws_requested=redraws, redraws_ok=row["redraws_ok"],
                                         people=row["people"], calls=row["calls"], windows=row["windows"]))
                    if size == 250:
                        store[(corpus, subset, fi)] = comp
            # reliability grid and profile for this subset
            fis = [idx_of[f] for f in feats if (corpus, subset, idx_of[f]) in store]
            if not fis:
                continue
            m = wpm.get(corpus, float("nan"))
            for fi in fis:
                comp = store[(corpus, subset, fi)]
                for k, n in grid_cells:
                    q = feature_quantities(comp, k, n)
                    row = dict(corpus=cc, subset=sc, feature=fi, k=k, n=n, words=C.WORDS * n, minutes=C.WORDS * n / m)
                    for nm, v in q.items():
                        val, lo, hi = cell_row(v)
                        row.update({nm: val, nm + "_lo": lo, nm + "_hi": hi})
                    grid_rows.append(row)
                for minutes in MINUTES_GRID:
                    n = minutes * m / C.WORDS
                    for k in C.KS:
                        q = feature_quantities(comp, k, n)
                        row = dict(corpus=cc, subset=sc, feature=fi, k=k, k_group=min(k, 3), minutes_target=minutes, n=n, words=C.WORDS * n)
                        for nm in ("reliability", "sem_raw", "sem_z", "sem_bp", "mdc_raw", "mdc_z", "mdc_bp"):
                            val, lo, hi = cell_row(q[nm])
                            row.update({nm: val, nm + "_lo": lo, nm + "_hi": hi})
                        mdcm_rows.append(row)
            if len(fis) == len(C.features_of(corpus)) or features is not None:
                comps = np.stack([store[(corpus, subset, fi)] for fi in fis])
                Z2f = limit_draws(len(fis), limit_full)
                Z2r = Z2f[:limit_redraw]
                pq = profile_quantities(comps, grid_cells, Z2f, Z2r)
                for ci, (k, n) in enumerate(grid_cells):
                    row = dict(corpus=cc, subset=sc, k=k, n=n, words=C.WORDS * n, minutes=C.WORDS * n / m, features=len(fis))
                    for nm, v in pq.items():
                        val, lo, hi = cell_row(v[:, ci])
                        row.update({nm: val, nm + "_lo": lo, nm + "_hi": hi})
                    prof_rows.append(row)
                mn_cells = [(k, minutes * m / C.WORDS) for minutes in MINUTES_GRID for k in C.KS]
                pqm = profile_quantities(comps, mn_cells, Z2f, Z2r)
                ci = 0
                for minutes in MINUTES_GRID:
                    for k in C.KS:
                        row = dict(corpus=cc, subset=sc, feature=C.PROFILE, k=k, k_group=min(k, 3), minutes_target=minutes, n=minutes * m / C.WORDS, words=minutes * m)
                        for nm, v in pqm.items():
                            val, lo, hi = cell_row(v[:, ci])
                            row.update({nm: val, nm + "_lo": lo, nm + "_hi": hi})
                        mdcm_rows.append(row)
                        ci += 1
                store[(corpus, subset, C.PROFILE)] = pq
            # empirical check
            ep = "em_%d_%d_pt" % (cc, sc)
            if ck.has(ep):
                pt = ck.load(ep)["cells"]
                rds = [ck.load(f"em_{cc}_{sc}_{a}_{b}")["cells"] for a, b in C.chunks(redraws, CHUNK) if ck.has(f"em_{cc}_{sc}_{a}_{b}")]
                red = np.concatenate(rds) if rds else np.full((0,) + pt.shape, np.nan)
                Fn = len(feats)
                order = [(f, k, n) for f in list(range(Fn)) + [C.PROFILE] for k in EMP_KS for n in C.NS]
                conf = []
                for ci, (f, k, n) in enumerate(order):
                    if f == C.PROFILE:
                        if (corpus, subset, C.PROFILE) not in store:
                            continue
                        pq = store[(corpus, subset, C.PROFILE)]
                        gi = grid_cells.index((k, n))
                        an = dict(reliability=pq["reliability"][0, gi], sem=pq["sem"][0, gi], mdc=pq["mdc_average"][0, gi])
                        fi_out = C.PROFILE
                    else:
                        fi_out = C.features_of(corpus).index(feats[f])
                        if (corpus, subset, fi_out) not in store:
                            continue
                        q = feature_quantities(store[(corpus, subset, fi_out)][0], k, n)
                        an = dict(reliability=float(q["reliability"]), sem=float(q["sem_raw"]), mdc=float(q["mdc_raw"]))
                    people = int(pt[ci, 3])
                    if people < MIN_EMP_PEOPLE:
                        continue
                    r_lo, r_hi = C.pct_interval(red[:, ci, 0]) if red.shape[0] else (float("nan"), float("nan"))
                    s_lo, s_hi = C.pct_interval(red[:, ci, 1]) if red.shape[0] else (float("nan"), float("nan"))
                    m_lo, m_hi = C.pct_interval(red[:, ci, 2]) if red.shape[0] else (float("nan"), float("nan"))
                    inside = int(r_lo <= an["reliability"] <= r_hi) if np.isfinite(r_lo) else -1
                    emp_rows.append(dict(corpus=cc, subset=sc, feature=fi_out, k=k, n=n, people=people, words_per_call=C.WORDS * n,
                                         reliability_analytic=float(an["reliability"]), reliability_empirical=float(pt[ci, 0]), reliability_empirical_lo=r_lo,
                                         reliability_empirical_hi=r_hi, confirmed=inside, sem_analytic=float(an["sem"]), sem_empirical=float(pt[ci, 1]),
                                         sem_empirical_lo=s_lo, sem_empirical_hi=s_hi, mdc_analytic=float(an["mdc"]), mdc_empirical=float(pt[ci, 2]),
                                         mdc_empirical_lo=m_lo, mdc_empirical_hi=m_hi))
                    if inside >= 0:
                        conf.append((inside, abs(an["reliability"] - pt[ci, 0])))
                if conf:
                    c_ = np.array(conf)
                    summary.append(dict(corpus=cc, subset=sc, cells=len(conf), confirmed=int(c_[:, 0].sum()), share_confirmed=float(c_[:, 0].mean()),
                                        median_abs_difference=float(np.median(c_[:, 1])), max_abs_difference=float(c_[:, 1].max()),
                                        not_confirmed_rule=int(c_[:, 0].mean() < 0.75)))
    thr_rows = thresholds(grid_rows, prof_rows)
    paths = {}
    for name, rows in (("components", comp_rows), ("reliability_grid", grid_rows), ("profile_grid", prof_rows), ("mdc_by_minutes", mdcm_rows),
                       ("empirical_check", emp_rows), ("empirical_summary", summary), ("thresholds", thr_rows), ("counts", cnt_rows)):
        if rows:
            p = out / f"followup_J_{name}.csv"
            C.write_table(p, rows)
            paths[name] = p
    if exp5_path is not None and Path(exp5_path).exists():
        rows = exp5_cross_check(ck, data, redraws, C.read_rows(exp5_path), wpm, features)
        if rows:
            p = out / "followup_J_exp5_check.csv"
            C.write_table(p, rows)
            paths["exp5_check"] = p
    C.numbers_only(list(paths.values()))
    return paths
def thresholds(grid_rows, prof_rows):
    """For R = 0.70, 0.80, 0.90: smallest k at each n and smallest n at each k whose interval lower end reaches the level; -1 = not reached in the grid.
    feature = index or 99 (profile). axis 0 = smallest k at each n (value = k), axis 1 = smallest n at each k (value = n)."""
    rows, cells = [], {}
    for r in grid_rows:
        cells.setdefault((r["corpus"], r["subset"], r["feature"]), []).append((r["k"], r["n"], r["reliability_lo"]))
    for r in prof_rows:
        cells.setdefault((r["corpus"], r["subset"], C.PROFILE), []).append((r["k"], r["n"], r["reliability_lo"]))
    for (c, s, f), lst in cells.items():
        for lev in LEVELS:
            for n in C.NS:
                ks = [k for k, nn, lo in lst if nn == n and np.isfinite(lo) and lo >= lev]
                rows.append(dict(corpus=c, subset=s, feature=f, level=lev, axis=0, fixed=n, smallest=min(ks) if ks else -1))
            for k in C.KS:
                ns = [nn for kk, nn, lo in lst if kk == k and np.isfinite(lo) and lo >= lev]
                rows.append(dict(corpus=c, subset=s, feature=f, level=lev, axis=1, fixed=k, smallest=min(ns) if ns else -1))
    return rows
def exp5_cross_check(ck, data, redraws, exp5_rows, wpm, features=None):
    """Experiment 5 reliabilities (CANDOR, features) against the J interval at the same calls and own words (J components of 250-word windows)."""
    rows = []
    feats = C.FEATURES
    for r in exp5_rows:
        if r.get("row_type") != "feature" or r["feature"] not in feats:
            continue
        fi = feats.index(r["feature"])
        comp, _ = load_comps(ck, "candor", "all", 250, fi, redraws) if ck.has("pt_" + unit_key("candor", "all", 250, fi)) else (None, None)
        if comp is None:
            continue
        k, words = int(float(r["conversations"])), float(r["words"])
        q = feature_quantities(comp, k, words / C.WORDS)["reliability"]
        v, lo, hi = cell_row(q)
        e5 = float(r["reliability"])
        rows.append(dict(feature=fi, k=k, minutes=float(r["minutes"]), words=words, reliability_exp5=e5, reliability_j=v, lo=lo, hi=hi,
                         inside=int(lo <= e5 <= hi) if np.isfinite(lo) else -1))
    return rows
# ------------------------------------------------------------------------------------------------ driver
def load_data():
    if not C.real_run_allowed():
        sys.exit("refused: the real main-cohort tables are read only with STUDY1_MAIN_RUN=1")
    return se.load_windows("main")
def exp1_table():
    return C.read_rows(C.ROOT / "outputs/tables/exp1_trait_state.csv")
def run_all(data, work, out, redraws, stages=("points", "validate", "redraws", "empirical", "tables"), exp1_rows=None, exp5_path=None, features=None, log=print, workers=1):
    ck = C.Ckpt(work)
    if "points" in stages:
        run_points(data, ck, features, exp1_rows=exp1_rows if exp1_rows is not None else exp1_table(), log=log)
    if "validate" in stages:
        rows, bad = validate(ck, data, exp1_rows if exp1_rows is not None else exp1_table(), features)
        C.write_table(Path(out) / "followup_J_validation.csv", rows)
        if bad:
            raise ValidationFailed(f"{bad} rows of followup_J_validation.csv fail the gate (REML deviance of the tight refit within {DEV_TOL} of the deviance at the stored Experiment 1 solution): "
                                   f"{bad} feature units fail; stop and report, no J result is read")
    if "redraws" in stages:
        run_redraws(data, ck, redraws, features, log=log, workers=workers)
    if "empirical" in stages:
        run_empirical(data, ck, redraws, sd_from_points(ck), features, log=log, workers=workers)
    paths = {}
    if "tables" in stages:
        wpm = {c: C.words_per_minute(data[c], c) for c in data if c in C.CORPORA}
        paths = build_tables(data, ck, redraws, out, wpm, exp5_path, features, log=log)
    return paths
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["points", "validate", "redraws", "empirical", "tables", "all"])
    ap.add_argument("--redraws", type=int, default=1000)
    ap.add_argument("--work", default=str(C.DATA / "followup_j"))
    ap.add_argument("--out", default=str(C.OUT))
    ap.add_argument("--features")
    ap.add_argument("--workers", type=int, default=None, help="worker processes for re-draws and the empirical check (default: par.workers(), at most 6; 1 = serial)")
    a = ap.parse_args(argv)
    stages = ("points", "validate", "redraws", "empirical", "tables") if a.stage == "all" else (a.stage,)
    feats = a.features.split(",") if a.features else None
    try:
        paths = run_all(load_data(), a.work, a.out, a.redraws, stages, features=feats, exp5_path=C.OUT.parent / "exp5_how_much.csv", workers=a.workers if a.workers else __import__('par').workers()[0])
    except ValidationFailed as e:
        print("VALIDATION FAILED:", e)
        sys.exit(3)
    print(json.dumps({k: str(v) for k, v in paths.items()}))
if __name__ == "__main__":
    main()
