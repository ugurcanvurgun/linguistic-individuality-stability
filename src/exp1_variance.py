"""Experiment 1 core (pilot step 5, P4): within- vs between-person variance by Gaussian REML plus cluster bootstrap.

FIXED RULES (frozen before any simulation or pilot fit was run; do not change after seeing results)
Model   y = intercept + person + session-within-person + window residual, all Gaussian, REML. Raw scale for every
        feature (no transformation chosen; scale label "raw"). One fit uses only valid windows.
REML    closed-form likelihood for the nested design, variances constrained >= 0, L-BFGS-B, four fixed starts, best kept.
        converged = objective finite and the projected gradient (components at the zero bound with a positive
        gradient count as zero) is at most 0.02 on the unit-variance scale. (First run used the optimiser's own
        success flag, which reports ABNORMAL line-search exits in about 10% of fits that sit at the optimum with
        gradient below 0.004; the flag was replaced and the simulation rerun. P4 pass rules were not touched.)
        boundary  = person or session variance below 1e-4 of the total variance.
Bootstrap  resample people (clusters) with replacement, B replicates, percentile 95% interval; refit each replicate.
        The pilot cluster is one host per show, so resampling hosts is resampling shows.
P4 rules   (a) planted variance components recovered within 10% (mean of the REML estimates over simulated datasets
        against the planted value; a planted zero uses an absolute tolerance of 0.05 of the total variance); the
        cluster bootstrap 95% interval covers the planted between-person share in at least 90% of simulated datasets
        (planted zero: lower bound within 0.02 of zero in at least 90%); the drift test (person-cluster bootstrap of
        the within-person slope on week) rejects zero in at most 10% of datasets without planted drift and
        in at least 80% with planted drift, with the mean slope within 10% of planted.
        (b) the between-person share 95% interval is narrower than 0.3 for at least 8 features.
Usage   python src/exp1_variance.py sim   | pilot
"""
from __future__ import annotations
import csv
import json
import os
import resource
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[1]
SIM_SEED = 20261129
PILOT_SEED = 20261130
SIM_REPS = 200
SIM_BOOT = 200
PILOT_BOOT = 1000
BOUNDARY_FRAC = 1e-4
REL_TOL = 0.10
ZERO_ABS_TOL = 0.05
ZERO_LOWER_TOL = 0.02
COVERAGE_MIN = 0.90
FALSE_POS_MAX = 0.10
POWER_MIN = 0.80
WIDTH_MAX = 0.30
FEATURES_NEEDED = 8


# ----------------------------------------------------------------------------------------------- model
def session_stats(y, pid, sid):
    """Per-session sufficient statistics. pid, sid are integer labels (sid unique across persons)."""
    y = np.asarray(y, float)
    _, s_inv = np.unique(sid, return_inverse=True)
    ns = s_inv.max() + 1
    n = np.bincount(s_inv, minlength=ns).astype(float)
    S = np.bincount(s_inv, weights=y, minlength=ns)
    Q = np.bincount(s_inv, weights=y * y, minlength=ns)
    owner = np.zeros(ns, int)
    owner[s_inv] = np.asarray(pid)
    _, owner = np.unique(owner, return_inverse=True)
    return n, S, Q, owner


def _nll(theta, n, S, Q, owner, P):
    sp, ss, se = theta
    se = max(se, 1e-12)
    d = se + n * ss
    ld = (n - 1) * np.log(se) + np.log(d)
    a, b = n / d, S / d
    c = (Q - ss * S * S / d) / se
    A = np.bincount(owner, a, P)
    B = np.bincount(owner, b, P)
    C = np.bincount(owner, c, P)
    LD = np.bincount(owner, ld, P)
    g = 1 + sp * A
    x1 = (A / g).sum()
    x2 = (B / g).sum()
    x3 = (C - sp * B * B / g).sum()
    return 0.5 * ((LD + np.log(g)).sum() + np.log(x1) + x3 - x2 * x2 / x1)


def fit_reml(n, S, Q, owner):
    """Return dict(sp, ss, se, converged, boundary, total, share_p, share_s, share_e, mu)."""
    P = owner.max() + 1
    N = n.sum()
    mean = S.sum() / N
    v = max(Q.sum() / N - mean * mean, 1e-300)
    scale = v
    # work on the unit-variance scale: divide Q by scale (S scaled by sqrt(scale))
    r = np.sqrt(scale)
    Ss, Qs = S / r, Q / scale
    starts = [(1 / 3, 1 / 3, 1 / 3), (0.5, 0.2, 0.3), (0.05, 0.05, 0.9), (0.8, 0.1, 0.1)]
    best = None
    for st in starts:
        try:
            res = minimize(_nll, st, args=(n, Ss, Qs, owner, P), method="L-BFGS-B",
                           bounds=[(0, 50), (0, 50), (1e-9, 50)], options={"ftol": 1e-13, "gtol": 1e-9, "maxiter": 500})
        except Exception:
            continue
        if np.isfinite(res.fun) and (best is None or res.fun < best.fun - 1e-10):
            best = res
    if best is None:
        return dict(sp=np.nan, ss=np.nan, se=np.nan, converged=False, boundary=False, total=np.nan,
                    share_p=np.nan, share_s=np.nan, share_e=np.nan)
    sp, ss, se = (best.x * scale)
    tot = sp + ss + se
    g = np.asarray(best.jac, float).copy()
    g[(best.x <= 1e-9) & (g > 0)] = 0.0
    converged = bool(np.isfinite(best.fun) and np.abs(g).max() <= 0.02)
    return dict(sp=sp, ss=ss, se=se, converged=converged, boundary=bool(min(sp, ss) < BOUNDARY_FRAC * tot),
                total=tot, share_p=sp / tot, share_s=ss / tot, share_e=se / tot)


def fit_arrays(y, pid, sid):
    return fit_reml(*session_stats(y, pid, sid))


def cluster_bootstrap(n, S, Q, owner, B, rng):
    """Resample people with replacement; refit. Returns list of fit dicts."""
    P = owner.max() + 1
    order = np.argsort(owner, kind="stable")
    n, S, Q, owner = n[order], S[order], Q[order], owner[order]
    starts = np.searchsorted(owner, np.arange(P))
    ends = np.searchsorted(owner, np.arange(P), side="right")
    out = []
    for _ in range(B):
        pick = rng.integers(0, P, P)
        idx = np.concatenate([np.arange(starts[p], ends[p]) for p in pick])
        new_owner = np.concatenate([np.full(ends[p] - starts[p], k) for k, p in enumerate(pick)])
        out.append(fit_reml(n[idx], S[idx], Q[idx], new_owner))
    return out


def pct_interval(vals, lo=2.5, hi=97.5):
    v = np.asarray([x for x in vals if np.isfinite(x)])
    if v.size == 0:
        return (np.nan, np.nan)
    return tuple(np.percentile(v, [lo, hi]))


# ----------------------------------------------------------------------------------------------- drift test
def person_slope(m, w, owner):
    """Pooled within-person slope of session means on week (person-centred)."""
    P = owner.max() + 1
    cnt = np.bincount(owner, minlength=P)
    wb = np.bincount(owner, w, P) / cnt
    mb = np.bincount(owner, m, P) / cnt
    wc, mc = w - wb[owner], m - mb[owner]
    den = (wc * wc).sum()
    return (wc * mc).sum() / den if den > 0 else np.nan


def drift_test(m, w, owner, B, rng):
    slope = person_slope(m, w, owner)
    P = owner.max() + 1
    order = np.argsort(owner, kind="stable")
    m, w, owner = m[order], w[order], owner[order]
    st = np.searchsorted(owner, np.arange(P))
    en = np.searchsorted(owner, np.arange(P), side="right")
    sl = []
    for _ in range(B):
        pick = rng.integers(0, P, P)
        idx = np.concatenate([np.arange(st[p], en[p]) for p in pick])
        no = np.concatenate([np.full(en[p] - st[p], k) for k, p in enumerate(pick)])
        sl.append(person_slope(m[idx], w[idx], no))
    lo, hi = pct_interval(sl)
    return slope, lo, hi, bool(lo > 0 or hi < 0)


# ----------------------------------------------------------------------------------------------- simulation
def pilot_design():
    """Pilot sizes only (sessions per person, weeks, windows per session). No keys, no text."""
    import polars as pl
    s = pl.read_parquet(ROOT / "data/derived/sessions.parquet")
    c = pl.read_csv(ROOT / "data/derived/pilot_cohort.csv").select(["episode_key", "week"])
    w = pl.read_parquet(ROOT / "data/derived/windows.parquet").filter((pl.col("feature_id") == "pronoun_rate") & pl.col("valid"))
    nw = w.group_by("session_id").len().rename({"len": "n_win"})
    d = s.select(["person_id", "session_id"]).join(c, left_on="session_id", right_on="episode_key").join(nw, on="session_id")
    d = d.sort(["person_id", "week"])
    _, owner = np.unique(d["person_id"].to_numpy(), return_inverse=True)
    return owner, d["week"].to_numpy().astype(float), d["n_win"].to_numpy().astype(int)


SETTINGS = [
    # name, between var, session var, residual var, drift slope per week
    ("typical", 0.5, 0.2, 0.3, 0.0),
    ("low_between", 0.15, 0.25, 0.60, 0.0),
    ("high_between", 0.8, 0.05, 0.15, 0.0),
    ("no_between", 0.0, 0.3, 0.7, 0.0),
    ("drift", 0.4, 0.1, 0.5, 0.2),
]


def simulate(rng, owner, week, nwin, vp, vs, ve, slope):
    P = owner.max() + 1
    cnt = np.bincount(owner, minlength=P)
    wbar = np.bincount(owner, week, P) / cnt
    sess_eff = rng.normal(0, np.sqrt(vs), owner.size) + slope * (week - wbar[owner])
    pers = rng.normal(0, np.sqrt(vp), P)[owner]
    sid = np.repeat(np.arange(owner.size), nwin)
    y = 10.0 + (pers + sess_eff)[sid] + rng.normal(0, np.sqrt(ve), sid.size)
    return y, owner[sid], sid


def run_sim(reps=SIM_REPS, boot=SIM_BOOT, out=None):
    owner, week, nwin = pilot_design()
    P = owner.max() + 1
    cnt = np.bincount(owner, minlength=P)
    wbar = np.bincount(owner, week, P) / cnt
    vweek = float(np.mean((week - wbar[owner]) ** 2))
    rng = np.random.default_rng(SIM_SEED)
    rows = []
    for name, vp, vs, ve, slope in SETTINGS:
        vs_comp = vs + slope ** 2 * vweek            # session variance the no-time model should see
        tot = vp + vs_comp + ve
        est = {k: [] for k in ("sp", "ss", "se", "share_p")}
        cover, lowok, widths, drift_rej, slopes, conv, bnd, boot_sd = [], [], [], [], [], [], [], []
        t0 = time.time()
        for r in range(reps):
            y, pid, sid = simulate(rng, owner, week, nwin, vp, vs, ve, slope)
            n, S, Q, ow = session_stats(y, pid, sid)
            f = fit_reml(n, S, Q, ow)
            for k in est:
                est[k].append(f[k])
            conv.append(f["converged"]); bnd.append(f["boundary"])
            bs = cluster_bootstrap(n, S, Q, ow, boot, rng)
            lo, hi = pct_interval([b["share_p"] for b in bs])
            target = vp / tot
            cover.append(lo <= target <= hi); lowok.append(lo <= ZERO_LOWER_TOL); widths.append(hi - lo)
            boot_sd.append(np.nanstd([b["share_p"] for b in bs], ddof=1))
            m = S / n
            wk = week  # sessions are in the same order as the design (sid order)
            sl, dlo, dhi, rej = drift_test(m, wk, ow, 200, rng)
            slopes.append(sl); drift_rej.append(rej)
        el = time.time() - t0
        mean = {k: float(np.nanmean(v)) for k, v in est.items()}
        planted = {"sp": vp, "ss": vs_comp, "se": ve, "share_p": vp / tot}

        def add(par, pl_, rec, tol, ok, note=""):
            rel = (rec - pl_) / pl_ if pl_ else float("nan")
            rows.append(dict(setting=name, parameter=par, planted=round(pl_, 6), recovered=round(rec, 6),
                             rel_error=round(rel, 4) if pl_ else "", tolerance=tol, pass_=ok, reps=reps, notes=note))
        for k, lab in (("sp", "between_person_variance"), ("ss", "session_variance_incl_drift"),
                       ("se", "window_residual_variance"), ("share_p", "between_person_share")):
            pl_, rec = planted[k], mean[k]
            if pl_ == 0:
                add(lab, pl_, rec, f"abs<={ZERO_ABS_TOL}" if k == "share_p" else f"abs<={ZERO_ABS_TOL}*total",
                    abs(rec) / (1 if k == "share_p" else tot) <= ZERO_ABS_TOL, "planted zero; mean of REML estimates")
            else:
                add(lab, pl_, rec, f"rel<={REL_TOL}", abs(rec - pl_) / pl_ <= REL_TOL, "mean of REML estimates")
        tgt = planted["share_p"]
        if tgt == 0:
            c = float(np.mean(lowok))
            add("bootstrap_ci_lower_near_zero_rate", 0.90, c, f">={COVERAGE_MIN}", c >= COVERAGE_MIN,
                f"share of datasets with interval lower bound <= {ZERO_LOWER_TOL}; mean width {np.mean(widths):.3f}")
        else:
            c = float(np.mean(cover))
            add("bootstrap_ci_coverage_between_share", 0.95, c, f">={COVERAGE_MIN}", c >= COVERAGE_MIN,
                f"nominal 0.95; mean width {np.mean(widths):.3f}")
        emp_sd = float(np.nanstd(est["share_p"], ddof=1))
        rows.append(dict(setting=name, parameter="bootstrap_se_over_empirical_sd_between_share", planted=1.0,
                         recovered=round(float(np.mean(boot_sd)) / emp_sd, 4) if emp_sd > 0 else "", rel_error="",
                         tolerance="information only", pass_="", reps=reps, notes="not part of the pass rule"))
        rej = float(np.mean(drift_rej))
        if slope == 0:
            add("drift_false_positive_rate", 0.05, rej, f"<={FALSE_POS_MAX}", rej <= FALSE_POS_MAX, "no drift planted")
        else:
            add("drift_power", 1.0, rej, f">={POWER_MIN}", rej >= POWER_MIN, "drift planted")
            ms = float(np.mean(slopes))
            add("drift_slope_per_week", slope, ms, f"rel<={REL_TOL}", abs(ms - slope) / slope <= REL_TOL, "mean over datasets")
        rows.append(dict(setting=name, parameter="fit_convergence_and_boundary", planted="", recovered=round(float(np.mean(conv)), 4),
                         rel_error="", tolerance="information only", pass_="", reps=reps,
                         notes=f"boundary fit share {np.mean(bnd):.3f}; {el:.0f}s"))
        print(name, f"{el:.0f}s", flush=True)
    for r in rows:
        r["pass"] = {True: "pass", False: "fail", "": "info"}[r.pop("pass_")]
    cols = ["setting", "parameter", "planted", "recovered", "rel_error", "tolerance", "pass", "reps", "notes"]
    out = out or ROOT / "pilot/simulation_check.csv"
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, cols)
        w.writeheader()
        w.writerows(rows)
    return rows


# ----------------------------------------------------------------------------------------------- pilot fit
def run_pilot(boot=PILOT_BOOT):
    import polars as pl
    gates = pl.read_csv(ROOT / "pilot/feature_gates.csv")
    feats = gates.filter(pl.col("gate_outcome") == "pass")["feature_id"].to_list()
    win = pl.read_parquet(ROOT / "data/derived/windows.parquet")
    rng = np.random.default_rng(PILOT_SEED)
    rows, times = [], {}
    for f in feats:
        t0 = time.time()
        d = win.filter((pl.col("feature_id") == f) & pl.col("valid") & pl.col("value").is_not_null())
        _, pid = np.unique(d["person_id"].to_numpy(), return_inverse=True)
        _, sid = np.unique(d["session_id"].to_numpy(), return_inverse=True)
        n, S, Q, ow = session_stats(d["value"].to_numpy(), pid, sid)
        fit = fit_reml(n, S, Q, ow)
        bs = cluster_bootstrap(n, S, Q, ow, boot, rng)
        row = dict(feature_id=f, scale="raw", n_hosts=int(ow.max() + 1), n_sessions=int(n.size), n_windows=int(n.sum()),
                   var_person=fit["sp"], var_session=fit["ss"], var_window=fit["se"], var_total=fit["total"],
                   share_person=fit["share_p"], share_session=fit["share_s"], share_window=fit["share_e"])
        for k, lab in (("share_p", "share_person"), ("share_s", "share_session"), ("share_e", "share_window"),
                       ("sp", "var_person"), ("ss", "var_session"), ("se", "var_window")):
            lo, hi = pct_interval([b[k] for b in bs])
            row[lab + "_lo"], row[lab + "_hi"] = lo, hi
        row["share_person_width"] = row["share_person_hi"] - row["share_person_lo"]
        row["converged"] = fit["converged"]
        row["boundary_fit"] = fit["boundary"]
        row["boot_reps"] = boot
        row["boot_converged_share"] = float(np.mean([b["converged"] for b in bs]))
        row["boot_boundary_share"] = float(np.mean([b["boundary"] for b in bs]))
        row["seconds"] = round(time.time() - t0, 2)
        rows.append(row)
        print(f, f"{row['seconds']}s", flush=True)
    out = ROOT / "pilot/variance_pilot.csv"
    cols = list(rows[0])
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, cols)
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 6) if isinstance(v, float) else v) for k, v in r.items()})
    meta = dict(features=feats, boot=boot, seed=PILOT_SEED, total_seconds=round(sum(r["seconds"] for r in rows), 1),
                peak_rss_mb=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 1),
                numpy=np.__version__, python=sys.version.split()[0])
    (ROOT / "pilot/p4_run_manifest.json").write_text(json.dumps(meta, indent=1))
    return rows


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    t0 = time.time()
    if cmd == "sim":
        run_sim()
    elif cmd == "pilot":
        run_pilot()
    else:
        sys.exit("usage: exp1_variance.py sim|pilot")
    print("elapsed_s", round(time.time() - t0, 1), "peak_rss_mb", round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 1))
