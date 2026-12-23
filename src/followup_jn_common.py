"""Shared helpers of follow-ups J, K, L, M, N (research plan 12i to 12m). No analysis lives here: window-table access, person re-draw rule, checkpoints,
seeds, the 16-feature order, and table writing. Real data are read only when STUDY1_MAIN_RUN=1 (the loaders of the drivers check this); the tests pass in
small simulated tables with a planted answer.

Seeds: SeedSequence([20270101, CODE, ...]) with CODE = 74 (J), 75 (K), 76 (L), 77 (M), 78 (N), as recorded in the plan.
Re-draw rule (plan 12f and 12i J1): people are drawn with replacement (whole histories), one draw shared by all features; every extra copy of a person gets its
own partner, call and episode codes.
Checkpoints: one .npz file per unit of work (atomic write); a unit whose file exists is not recomputed, so every driver is resumable.
"""
from __future__ import annotations
import os
import sys
from pathlib import Path
import numpy as np
import polars as pl
from scipy.optimize import minimize
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "candor"))
import crossed_reml as cr  # noqa: E402
import followup_d as fd  # noqa: E402
import study_exps as se  # noqa: E402
SEED0 = 20270101
CODES = dict(J=74, K=75, L=76, M=77, N=78)
FEATURES = list(fd.FEATURES)                    # the 16 features in the order of FAMILY in src/followup_d.py (registry unchanged)
SPORC_FEATURES = FEATURES[:12]                  # the 12 defined for SPoRC (no speech rate, filler rate, um ratio, assent rate)
CORPORA = ("candor", "sporc")
SUBSETS = {"candor": ["all"], "sporc": ["all", "solo", "guest"]}
SUBSET_CODE = {"all": 0, "solo": 1, "guest": 2}
PROFILE = 99                                    # feature index used for the 16-feature profile in every table
OUT = ROOT / "outputs/tables/followups"
DATA = ROOT / "data/derived"
NS = [1, 2, 3, 4, 6, 8, 10, 12]                 # windows of 250 own words from the start of a call (J grid)
KS = list(range(1, 9))                          # calls (candor) or episodes (sporc)
WORDS = 250
# ------------------------------------------------------------------------------------------------ tight optimiser (plan 12i, amendment of 3 Dec 2026)
# Every variance-component fit of J to N uses these functions (the Experiment 1 code path and its outputs are not touched): optimiser ftol 1e-15, gtol 1e-10,
# maxiter 2000, several starts (warm start, the Experiment 1 solution when it is known, 0.5 and 2.0), the lowest deviance is kept.
TIGHT = {"ftol": 1e-15, "gtol": 1e-10, "maxiter": 2000}
def _best_run(fun, starts, bounds):
    best = None
    for x0 in starts:
        try:
            res = minimize(fun, x0, method="L-BFGS-B", bounds=bounds, options=TIGHT)
        except Exception:
            continue
        if np.isfinite(res.fun) and res.fun < 1e29 and (best is None or res.fun < best.fun):
            best = res
    return best
def crossed_fit_tight(X, factors, y, starts=()):
    """Crossed REML as crossed_reml.Crossed.fit with the tight optimiser. starts = theta vectors (relative scales) tried before 0.5 and 2.0. Adds `deviance`."""
    D = cr.Crossed(X, factors)
    y = np.asarray(y, float)
    ZtY, XtY, yy = D.Z.T @ y, D.X.T @ y, y @ y
    k = len(D.sizes)
    st = [np.maximum(np.asarray(s, float), 1e-3) for s in starts if s is not None] + [np.full(k, 0.5), np.full(k, 2.0)]
    best = _best_run(lambda th: D.deviance(th, ZtY, XtY, yy)[0], st, [(0, 20)] * k)
    if best is None:
        raise RuntimeError("no start gave a finite deviance")
    th = best.x
    _, beta, (S, r2) = D.deviance(th, ZtY, XtY, yy)
    s2 = r2 / (D.n - D.p)
    cov = np.linalg.inv(S) * s2
    return dict(beta=beta, se=np.sqrt(np.maximum(np.diag(cov), 0)), sigma2=s2, var=s2 * th ** 2, theta=th,
                converged=bool(best.success or best.status == 2), nfev=int(best.nfev), deviance=float(best.fun))
def crossed_deviance_at(X, factors, y, theta):
    D = cr.Crossed(X, factors)
    y = np.asarray(y, float)
    return float(D.deviance(np.asarray(theta, float), D.Z.T @ y, D.X.T @ y, y @ y)[0])
def fit_rows_tight(y, person, partner, call, X, starts=()):
    """As exp1_partner.fit_rows (person, partner, person-call, residual variances), tight optimiser."""
    f = crossed_fit_tight(X, [person, partner, call], y, starts)
    v = np.append(f["var"], f["sigma2"])
    sh = v / v.sum()
    return dict(vp=v[0], vq=v[1], vs=v[2], ve=v[3], share_p=sh[0], share_q=sh[1], share_s=sh[2], share_e=sh[3], beta=f["beta"], theta=f["theta"],
                converged=f["converged"], boundary=bool(np.any(f["theta"] < 1e-4)), deviance=f["deviance"])
def _x_scaled(n, S, Q):
    N = n.sum()
    mean = S.sum() / N
    scale = max(Q.sum() / N - mean * mean, 1e-300)
    return scale, S / np.sqrt(scale), Q / scale
def sporc_deviance_at(n, S, Q, owner, Z, comps):
    """Deviance (twice the REML negative log likelihood up to a constant that depends on the data only) at raw components (person, session, window)."""
    import exp1_trait_state as e1
    scale, Ss, Qs = _x_scaled(n, S, Q)
    th = np.maximum(np.asarray(comps, float) / scale, [0, 0, 1e-9])
    return float(2 * e1._nll_x(th, n, Ss, Qs, owner, Z, int(owner.max() + 1)))
def fit_reml_x_tight(n, S, Q, owner, Z, starts=(), check=True):
    """As exp1_trait_state.fit_reml_x (REML with session-level fixed effects) with the tight optimiser; starts = raw (person, session, window) components tried
    before 0.5 and 2.0 (on the unit-variance scale). Adds `deviance`."""
    import exp1_trait_state as e1
    import exp1_variance as ev
    P = int(owner.max() + 1)
    scale, Ss, Qs = _x_scaled(n, S, Q)
    st = [np.maximum(np.asarray(s, float) / scale, [1e-6, 1e-6, 1e-6]) for s in starts if s is not None] + [np.full(3, 0.5), np.full(3, 2.0)]
    args = (n, Ss, Qs, owner, Z, P)
    best = _best_run(lambda th: e1._nll_x(th, *args) / P, st, [(0, 50), (0, 50), (1e-9, 50)])
    if best is None:
        return dict(sp=np.nan, ss=np.nan, se=np.nan, converged=False, boundary=False, total=np.nan, share_p=np.nan, share_s=np.nan, share_e=np.nan, deviance=np.nan)
    sp, ss, se_ = best.x * scale
    tot = sp + ss + se_
    conv = e1._proj_grad(best.x, args) <= 1e-3 if check else bool(best.success or best.status == 2)
    return dict(sp=sp, ss=ss, se=se_, converged=bool(conv), boundary=bool(min(sp, ss) < ev.BOUNDARY_FRAC * tot), total=tot,
                share_p=sp / tot, share_s=ss / tot, share_e=se_ / tot, deviance=float(2 * P * best.fun))
def features_of(corpus):
    return FEATURES if corpus == "candor" else SPORC_FEATURES
def corpus_code(corpus):
    return CORPORA.index(corpus)
def seed_rng(code, *parts):
    return np.random.default_rng(np.random.SeedSequence([SEED0, CODES[code], *[int(p) for p in parts]]))
def real_run_allowed():
    return os.environ.get("STUDY1_MAIN_RUN") == "1"
# ------------------------------------------------------------------------------------------------ checkpoints
class Ckpt:
    """One .npz per unit of work under `root`; `has` and `load` make a rerun skip finished units."""
    def __init__(self, root):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
    def path(self, name):
        return self.root / f"{name}.npz"
    def has(self, name):
        return self.path(name).exists()
    def save(self, name, **arrays):
        tmp = self.root / f"{name}.tmp.npz"
        np.savez(tmp, **arrays)
        os.replace(tmp, self.path(name))
    def load(self, name):
        with np.load(self.path(name)) as z:
            return {k: z[k] for k in z.files}
def chunks(n, size):
    """[(first, last+1), ...] covering range(n)."""
    return [(a, min(a + size, n)) for a in range(0, n, size)]
# ------------------------------------------------------------------------------------------------ people and re-draws
def person_col(corpus):
    return "person" if corpus == "candor" else "host"
def call_col(corpus):
    return "conv" if corpus == "candor" else "episode"
def global_people(df, corpus):
    """Sorted people of a corpus table (all subsets): the index space of the shared re-draw."""
    return np.unique(df[person_col(corpus)].to_numpy().astype(str))
def draw_pick(rng, P):
    """One re-draw of people: slots hold person numbers (with replacement) and the copy number of each slot (0 for the first slot of a person, ...)."""
    import exp2_minutes as e2
    pick = rng.integers(0, P, P)
    return pick, e2.copy_number(pick, P)
def pct_interval(vals, lo=2.5, hi=97.5):
    v = np.asarray(vals, float)
    v = v[np.isfinite(v)]
    if v.size < 2:
        return float("nan"), float("nan")
    return float(np.percentile(v, lo)), float(np.percentile(v, hi))
def write_table(path, rows):
    """Numbers-only table (rows of dicts); the order of rows is fixed by write_rows."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    se.write_rows(path, rows)
def read_rows(path):
    import csv
    with open(path) as fh:
        return list(csv.DictReader(fh))
def write_note(path, lines):
    """Free-text note (skipped parts, gates). Not a table; it names fields, never people."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("\n".join(lines) + "\n")
def numbers_only(paths):
    cells, bad = se.check_numbers_only(paths)
    if bad:
        raise RuntimeError(f"{bad} of {cells} cells are not numbers in {[str(p) for p in paths]}")
    return cells
# ------------------------------------------------------------------------------------------------ call-level views of a window table
def words_per_minute(df, corpus, size=WORDS):
    """Median own words per elapsed minute over person-calls with 3 or more windows (as Experiment 5)."""
    pc, cc = person_col(corpus), call_col(corpus)
    w = df.filter(pl.col("size") == size).group_by(pc, cc).agg(pl.len().alias("n"), pl.col("minute").min().alias("t0"), pl.col("minute").max().alias("t1"))
    w = w.filter((pl.col("n") >= 3) & (pl.col("t1") > pl.col("t0")))
    return float(np.median(size * (w["n"].to_numpy() - 1) / (w["t1"].to_numpy() - w["t0"].to_numpy())))
class Calls:
    """Call-level table of one corpus subset: rows = calls sorted by person, day, call key; Y[c, f, j] = value of window j (0-based) of call c for feature f
    (NaN where the window is missing or the feature is undefined); M[c, f, n-1] = mean of the first n windows when all n are present, else NaN.
    People are numbered in the sorted order of the corpus people (the shared index space of the re-draw)."""
    def __init__(self, df, corpus, subset, features, size=WORDS, max_n=max(NS), people=None):
        pc, cc = person_col(corpus), call_col(corpus)
        d = df.filter(pl.col("size") == size)
        if corpus == "sporc":
            d = d.filter(pl.col("etype").is_in(["solo", "guest"] if subset == "all" else [subset]))
        self.people = people if people is not None else np.unique(d[pc].to_numpy().astype(str))
        has_p = corpus == "candor" and "partner" in d.columns
        calls = d.select(pc, cc, "day", *(["partner"] if has_p else [])).unique(subset=[pc, cc], keep="first").sort(pc, "day", cc).with_columns(pl.int_range(pl.len()).alias("_c"))
        d = d.join(calls.select(pc, cc, "_c"), on=[pc, cc]).filter(pl.col("k") < max_n)
        self.n_calls = calls.height
        self.person = np.searchsorted(self.people, calls[pc].to_numpy().astype(str))
        self.call_key = calls[cc].to_numpy().astype(str)
        self.day = calls["day"].to_numpy().astype(float)
        self.partner = calls["partner"].to_numpy().astype(str) if has_p else None
        c, k = d["_c"].to_numpy(), d["k"].to_numpy()
        self.Y = np.full((self.n_calls, len(features), max_n), np.nan)
        for i, f in enumerate(features):
            v = d[f].to_numpy().astype(float)
            self.Y[c, i, k] = v
        with np.errstate(invalid="ignore"):
            self.M = np.cumsum(self.Y, axis=2) / np.arange(1, max_n + 1)
        self.features = list(features)
        self.n_people_all = self.people.size
        self.calls_per_person = np.bincount(self.person, minlength=self.people.size)
def person_starts(person, P):
    """Start row and length of each person in rows sorted by person."""
    ln = np.bincount(person, minlength=P)
    return np.cumsum(ln) - ln, ln
def expand_redraw(person, P, pick, copyno):
    """Rows of a re-draw: row index of every call of every drawn slot, the slot of each row and its copy number. Rows must be sorted by person."""
    st, ln = person_starts(person, P)
    lens = ln[pick]
    tot = int(lens.sum())
    idx = np.repeat(st[pick], lens) + (np.arange(tot) - np.repeat(np.cumsum(lens) - lens, lens))
    slot = np.repeat(np.arange(pick.size), lens)
    return idx, slot, copyno[slot]

# ------------------------------------------------------------------------------------------------ worker pool (engineering only; seeds depend on the re-draw index, not on the process)
def run_pool(fn, tasks, nw=None, initializer=None, initargs=(), log=print, label="chunks"):
    """Run independent tasks (each writes its own checkpoint) over a spawn pool: par.workers() default, memory guard par.guarded, imap_unordered, chunksize 1.
    nw <= 1 runs the tasks in this process. The parent only collects."""
    import multiprocessing as mp
    import time
    import par
    mn = par.workers()[1]
    if nw is None:
        nw = par.workers()[0]
    total, done, t0 = len(tasks), 0, time.time()
    if not total:
        return
    log(f"{label} to run: {total} (workers {nw})")
    def tick():
        el = time.time() - t0
        log(f"  {label} {done}/{total} elapsed {el:.0f}s eta {el / max(done, 1) * (total - done):.0f}s")
    if nw <= 1:
        if initializer:
            initializer(*initargs)
        for t in tasks:
            fn(t)
            done += 1
            if done % 25 == 0 or done == total:
                tick()
        return
    with mp.get_context("spawn").Pool(nw, initializer=initializer, initargs=initargs) as pool:
        for _ in pool.imap_unordered(fn, par.guarded(iter(tasks), mn), chunksize=1):
            done += 1
            if done % 25 == 0 or done == total:
                tick()

# ------------------------------------------------------------------------------------------------ chunk loops of K, L, M, N over the worker pool
WORKERS = 1                    # set by the drivers (par.workers()); 1 = serial (the default of the tests and of direct calls)
_CHUNK_FN = None
def _chunk_init(blob):
    global _CHUNK_FN
    import cloudpickle
    _CHUNK_FN = cloudpickle.loads(blob)
def _chunk_task(t):
    name, a, b, root = t
    Ckpt(root).save(name, **_CHUNK_FN(a, b))
    return name
def fill_ranges(ck, names_ranges, chunk_fn, log=print, label="chunks"):
    """Compute the missing checkpoint files. names_ranges = [(file name, a, b)]; chunk_fn(a, b) -> dict of arrays saved under that name. With WORKERS > 1 the
    missing chunks run over a spawn pool (the function and the data it closes over are sent once per worker with cloudpickle); each worker writes its own file, so the
    files and values are those of the serial loop (seeds depend on the replicate number only)."""
    todo = [(n, a, b) for n, a, b in names_ranges if not ck.has(n)]
    if not todo:
        return
    if WORKERS <= 1 or len(todo) < 2:
        for n, a, b in todo:
            ck.save(n, **chunk_fn(a, b))
        return
    import cloudpickle
    run_pool(_chunk_task, [(n, a, b, str(ck.root)) for n, a, b in todo], min(WORKERS, len(todo)), _chunk_init, (cloudpickle.dumps(chunk_fn),), log, label)
def fill_chunks(ck, prefix, B, chunk, fn, key, dtype=None, log=print):
    """Chunks a..b-1 of replicates of B: file <prefix>_<a>_<b> holds np.array([fn(r) for r in a..b-1]) under `key`."""
    def chunk_fn(a, b):
        return {key: np.array([fn(r) for r in range(a, b)], dtype) if dtype else np.array([fn(r) for r in range(a, b)])}
    fill_ranges(ck, [(f"{prefix}_{a}_{b}", a, b) for a, b in chunks(B, chunk)], chunk_fn, log, prefix)
