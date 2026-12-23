"""Experiment 1 (updated, re-pilot v2 R5): trait-state variance model WITH fixed effects for conversation number and date.
Model   y = intercept + b_conv * conversation_number + b_date * date + person + conversation-within-person + window residual,
        Gaussian REML (closed form for the nested design, session-level covariates), variances >= 0. Reuses the session
        sufficient statistics, the percentile helper and the convergence/boundary rules of src/exp1_variance.py.
        Person-clustered bootstrap (people resampled with replacement, whole histories kept together).
FIXED RULES (R5, the analysis plan; written before any simulation was run; never changed after seeing results)
  Simulation on the LAYOUT of both main cohorts (CANDOR: people with >=2 eligible calls; SPoRC: hosts with >=3 weeks), values invented.
  Settings: the five pilot-1 settings (typical, low_between, high_between, no_between, drift) plus planted change over conversation number.
  Pass: planted variance components (person, conversation, window) recovered within 10% (mean of REML estimates over 200 datasets;
  a planted zero uses an absolute tolerance of 0.05 of the total variance) in ALL settings of BOTH layouts, and the 95% bootstrap
  interval (200 replicates) covers the planted person share in at least 90% of datasets (planted zero: lower bound <= 0.02 in >=90%).
  Drift setting: date slope 0.4 per SD of date. Conversation-change setting: slope 0.3 per SD of conversation number.
  Datasets 200 per setting and layout, seeds fixed (SeedSequence([20261205, layout, setting, replicate])).
Usage   python src/exp1_trait_state.py sim [--repeat N]
"""
from __future__ import annotations
import csv
import multiprocessing as mp
import sys
import time
from pathlib import Path
import numpy as np
from scipy.optimize import minimize

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import exp1_variance as ev  # noqa: E402
import par  # noqa: E402

SEED = 20261205
REPS = 200
BOOT = 200
REL_TOL, ZERO_ABS_TOL, ZERO_LOWER_TOL, COVERAGE_MIN = ev.REL_TOL, ev.ZERO_ABS_TOL, ev.ZERO_LOWER_TOL, ev.COVERAGE_MIN
B_DATE, B_CONV = 0.4, 0.3
SETTINGS = [  # name, between, conversation, residual, date slope, conversation slope (per SD)
    ("typical", 0.5, 0.2, 0.3, 0.0, 0.0),
    ("low_between", 0.15, 0.25, 0.60, 0.0, 0.0),
    ("high_between", 0.8, 0.05, 0.15, 0.0, 0.0),
    ("no_between", 0.0, 0.3, 0.7, 0.0, 0.0),
    ("drift", 0.4, 0.1, 0.5, B_DATE, 0.0),
    ("conv_change", 0.4, 0.1, 0.5, 0.0, B_CONV),
]


# ----------------------------------------------------------------------------------------------- model
def _nll_x(theta, n, S, Q, owner, Z, P):
    sp, ss, se = theta
    se = max(se, 1e-12)
    d = se + n * ss
    ld = (n - 1) * np.log(se) + np.log(d)
    a, b = n / d, S / d
    c = (Q - ss * S * S / d) / se
    A, B, C, LD = (np.bincount(owner, v, P) for v in (a, b, c, ld))
    g = 1 + sp * A
    Za = np.stack([np.bincount(owner, a * Z[:, j], P) for j in range(Z.shape[1])], axis=1)
    M = (Z.T * a) @ Z - sp * (Za.T / g) @ Za
    u = Z.T @ b - sp * (Za.T / g) @ B
    ctot = C.sum() - sp * (B * B / g).sum()
    sign, logdet = np.linalg.slogdet(M)
    if sign <= 0:
        return 1e30
    return 0.5 * ((LD + np.log(g)).sum() + logdet + ctot - u @ np.linalg.solve(M, u))


def _proj_grad(theta, args, h=1e-5):
    """Central-difference gradient of the per-window objective, components at the zero bound with positive gradient set to 0."""
    n = args[0]
    g = np.zeros(3)
    for i in range(3):
        e = np.zeros(3)
        e[i] = h
        g[i] = (_nll_x(np.maximum(theta + e, 0), *args) - _nll_x(np.maximum(theta - e, 0), *args)) / (2 * h)
    g = g / n.sum()
    g[(theta <= 1e-9) & (g > 0)] = 0.0
    return np.abs(g).max()


def fit_reml_x(n, S, Q, owner, Z, warm=None, check=True):
    """REML with session-level fixed effects Z (n_sessions x k, include the intercept column).
    Returns dict like ev.fit_reml. warm = (sp, ss, se) on the raw scale gives a one-start fit (bootstrap replicates).
    The objective is divided by the number of people (the old absolute-gradient rule of exp1_variance cannot be met by
    finite differences at 10^5 windows); converged = central-difference gradient per window <= 1e-3 on the unit-variance
    scale (checked for the point fit only; replicates report the optimiser's own flag)."""
    P = owner.max() + 1
    N = n.sum()
    mean = S.sum() / N
    scale = max(Q.sum() / N - mean * mean, 1e-300)
    r = np.sqrt(scale)
    Ss, Qs = S / r, Q / scale
    starts = [(1 / 3, 1 / 3, 1 / 3), (0.5, 0.2, 0.3), (0.05, 0.05, 0.9), (0.8, 0.1, 0.1)]
    if warm is not None:
        starts = [tuple(np.maximum(np.asarray(warm) / scale, 1e-6))] + starts[:1]
    best = None
    for st in starts:
        try:
            res = minimize(lambda th: _nll_x(th, n, Ss, Qs, owner, Z, P) / P, st, method="L-BFGS-B",
                           bounds=[(0, 50), (0, 50), (1e-9, 50)], options={"ftol": 1e-9, "gtol": 1e-6, "maxiter": 500})
        except Exception:
            continue
        if np.isfinite(res.fun) and res.fun < 1e29 and (best is None or res.fun < best.fun - 1e-10):
            best = res
        if warm is not None and best is not None and best.success:
            break
    if best is None:
        return dict(sp=np.nan, ss=np.nan, se=np.nan, converged=False, boundary=False, total=np.nan,
                    share_p=np.nan, share_s=np.nan, share_e=np.nan)
    sp, ss, se = best.x * scale
    tot = sp + ss + se
    conv = _proj_grad(best.x, (n, Ss, Qs, owner, Z, P)) <= 1e-3 if check else bool(best.success)
    return dict(sp=sp, ss=ss, se=se, converged=bool(conv),
                boundary=bool(min(sp, ss) < ev.BOUNDARY_FRAC * tot),
                total=tot, share_p=sp / tot, share_s=ss / tot, share_e=se / tot)


def beta_hat(n, S, owner, Z, sp, ss, se):
    """GLS fixed-effect estimates at given variance components."""
    P = owner.max() + 1
    d = se + n * ss
    a, b = n / d, S / d
    A, B = np.bincount(owner, a, P), np.bincount(owner, b, P)
    g = 1 + sp * A
    Za = np.stack([np.bincount(owner, a * Z[:, j], P) for j in range(Z.shape[1])], axis=1)
    M = (Z.T * a) @ Z - sp * (Za.T / g) @ Za
    u = Z.T @ b - sp * (Za.T / g) @ B
    return np.linalg.solve(M, u)


def cluster_bootstrap_x(n, S, Q, owner, Z, B, rng, warm=None):
    """Resample people with replacement (sessions stay with their person); refit each replicate. Arrays sorted by owner."""
    P = owner.max() + 1
    st = np.searchsorted(owner, np.arange(P))
    ln = np.bincount(owner, minlength=P)
    out = []
    for _ in range(B):
        pick = rng.integers(0, P, P)
        lens = ln[pick]
        tot = lens.sum()
        offs = np.repeat(np.cumsum(lens) - lens, lens)
        idx = np.repeat(st[pick], lens) + (np.arange(tot) - offs)
        new_owner = np.repeat(np.arange(P), lens)
        out.append(fit_reml_x(n[idx], S[idx], Q[idx], new_owner, Z[idx], warm=warm, check=False))
    return out


# ----------------------------------------------------------------------------------------------- layouts
def conv_number(owner, key):
    """Rank (1..) of each session within its person by key (ties by position)."""
    order = np.lexsort((np.arange(owner.size), key, owner))
    rank = np.empty(owner.size)
    cnt = np.bincount(owner)
    start = np.cumsum(cnt) - cnt
    rank[order] = np.arange(owner.size) - np.repeat(start, cnt) + 1
    return rank


def load_layouts():
    import polars as pl
    out = {}
    c = pl.read_parquet(ROOT / "data/derived/layout_candor_main.parquet")
    _, owner = np.unique(c["person"].to_numpy(), return_inverse=True)
    day = c["day"].to_numpy().astype(float)
    order = np.lexsort((c["conv"].to_numpy(), day, owner))
    owner, day = owner[order], day[order]
    nwin = np.maximum(1, c["n_win"].to_numpy()[order] // 2).astype(int)           # 500-word windows
    out["candor"] = (owner, conv_number(owner, day), day, nwin)
    s = pl.read_parquet(ROOT / "data/derived/layout_sporc_main.parquet").sort(["host", "week"])
    _, owner = np.unique(s["host"].to_numpy(), return_inverse=True)
    day = s["day"].to_numpy().astype(float)
    out["sporc"] = (owner, conv_number(owner, day), day, np.maximum(1, s["n_win"].to_numpy()).astype(int))
    return out


def simulate(rng, owner, convn, day, nwin, vp, vs, ve, b_date, b_conv):
    P = owner.max() + 1
    zc, zd = (convn - convn.mean()) / convn.std(), (day - day.mean()) / day.std()
    mu = 10.0 + b_conv * zc + b_date * zd
    sess = mu + rng.normal(0, np.sqrt(vp), P)[owner] + rng.normal(0, np.sqrt(vs), owner.size)
    sid = np.repeat(np.arange(owner.size), nwin)
    y = sess[sid] + rng.normal(0, np.sqrt(ve), sid.size)
    return y, sid, np.column_stack([np.ones(owner.size), zc, zd])


# ----------------------------------------------------------------------------------------------- simulation
_G = {}


def _init(layouts):
    _G["L"] = layouts


def run_one(task):
    lay, si, rep, boot = task
    owner, convn, day, nwin = _G["L"][lay]
    name, vp, vs, ve, bd, bc = SETTINGS[si]
    rng = np.random.default_rng(np.random.SeedSequence([SEED, 0 if lay == "candor" else 1, si, rep]))
    y, sid, Z = simulate(rng, owner, convn, day, nwin, vp, vs, ve, bd, bc)
    n, S, Q, ow = ev.session_stats(y, owner[sid], sid)       # sessions are in design order, sorted by person
    f = fit_reml_x(n, S, Q, ow, Z)
    old = ev.fit_reml(n, S, Q, ow)                           # old model (no fixed effects), information only
    bs = cluster_bootstrap_x(n, S, Q, ow, Z, boot, rng, warm=(f["sp"], f["ss"], f["se"]))
    lo, hi = ev.pct_interval([b["share_p"] for b in bs])
    return dict(sp=f["sp"], ss=f["ss"], se=f["se"], share_p=f["share_p"], conv=f["converged"], lo=lo, hi=hi,
                old_share=old["share_p"],
                bconv=float(beta_hat(n, S, ow, Z, f["sp"], f["ss"], f["se"])[1]))


def summarise(lay, si, res, reps, secs):
    name, vp, vs, ve, bd, bc = SETTINGS[si]
    tot = vp + vs + ve
    rows = []

    def add(par_, planted, rec, tol, ok, note=""):
        rel = (rec - planted) / planted if planted else ""
        rows.append(dict(layout=lay, setting=name, parameter=par_, planted=round(planted, 6), recovered=round(rec, 6),
                         rel_error=round(rel, 4) if planted else "", tolerance=tol, result=ok, reps=reps, notes=note))
    for k, lab, pl_ in (("sp", "between_person_variance", vp), ("ss", "conversation_variance", vs),
                        ("se", "window_residual_variance", ve), ("share_p", "between_person_share", vp / tot)):
        rec = float(np.nanmean([r[k] for r in res]))
        if pl_ == 0:
            add(lab, pl_, rec, f"abs<={ZERO_ABS_TOL}" + ("" if k == "share_p" else "*total"),
                "PASS" if abs(rec) / (1 if k == "share_p" else tot) <= ZERO_ABS_TOL else "FAIL", "planted zero")
        else:
            add(lab, pl_, rec, f"rel<={REL_TOL}", "PASS" if abs(rec - pl_) / pl_ <= REL_TOL else "FAIL", "mean of REML estimates")
    lo = np.array([r["lo"] for r in res])
    hi = np.array([r["hi"] for r in res])
    if vp == 0:
        c = float(np.mean(lo <= ZERO_LOWER_TOL))
        add("ci_lower_near_zero_rate", 0.90, c, f">={COVERAGE_MIN}", "PASS" if c >= COVERAGE_MIN else "FAIL",
            f"interval lower bound <= {ZERO_LOWER_TOL}; mean width {np.mean(hi - lo):.3f}")
    else:
        c = float(np.mean((lo <= vp / tot) & (vp / tot <= hi)))
        add("ci_coverage_between_share", 0.95, c, f">={COVERAGE_MIN}", "PASS" if c >= COVERAGE_MIN else "FAIL",
            f"nominal 0.95; mean width {np.mean(hi - lo):.3f}")
    if bc:
        add("conversation_number_slope_per_SD", bc, float(np.mean([r["bconv"] for r in res])), "information only", "info",
            "fixed effect, mean over datasets")
    add("fit_converged_share", 1.0, float(np.mean([r["conv"] for r in res])), "information only", "info", f"{secs:.0f}s")
    add("old_model_between_share_no_fixed_effects", vp / tot, float(np.nanmean([r["old_share"] for r in res])),
        "information only", "info", "pilot-1 model without conversation number or date")
    return rows


def run_sim(reps=REPS, boot=BOOT, out=None, repeat=0, only=None):
    layouts = load_layouts()
    nw, mn = par.workers()
    rows = []
    for lay in ("candor", "sporc"):
        if only and lay not in only:
            continue
        for si in range(len(SETTINGS)):
            t0 = time.time()
            tasks = par.guarded(((lay, si, r, boot) for r in range(reps)), mn)
            with mp.Pool(nw, initializer=_init, initargs=(layouts,)) as pool:
                res = list(pool.imap(run_one, tasks, chunksize=2))
            rows += summarise(lay, si, res, reps, time.time() - t0)
            print(lay, SETTINGS[si][0], f"{time.time() - t0:.0f}s", flush=True)
    rule = [r for r in rows if r["result"] in ("PASS", "FAIL")]
    ok = all(r["result"] == "PASS" for r in rule)
    rows.append(dict(layout="all", setting="all", parameter="R5_overall", planted="", recovered="", rel_error="",
                     tolerance="all components within tolerance and coverage >= 0.90 in every setting and layout",
                     result="PASS" if ok else "FAIL", reps=reps,
                     notes=f"repeat_number={repeat}; rules passed {sum(r['result'] == 'PASS' for r in rule)} of {len(rule)}"))
    cols = ["layout", "setting", "parameter", "planted", "recovered", "rel_error", "tolerance", "result", "reps", "notes"]
    with open(out or ROOT / "pilot_v2/simulation_exp1.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, cols)
        w.writeheader()
        w.writerows(rows)
    return rows


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "sim":
        rep = int(sys.argv[sys.argv.index("--repeat") + 1]) if "--repeat" in sys.argv else 0
        t0 = time.time()
        run_sim(repeat=rep)
        print("elapsed_s", round(time.time() - t0, 1))
    else:
        sys.exit("usage: exp1_trait_state.py sim [--repeat N]")
