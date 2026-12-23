"""Experiment 4 (practice across successive stranger conversations, CANDOR) and its simulation check R6 (re-pilot v2).
Method (research plan section 11; statistics are regressions across people on pseudonymous keys only):
  1 feature level on person-call means: y ~ conversation number (1..5, later calls pooled as 5) + days since previous call
    + calendar date (control) + total number of calls of the person (attrition covariate) + (1|person) + (1|partner).
    FULL = crossed mixed model (statsmodels REML); FAST = OLS with person-clustered SEs. Days since the previous call is undefined for
    call 1: it takes the person's mean gap (no indicator, so the first-to-second-call step stays in the conversation-number slope).
  2 early-minute self-match (first 6 minutes = bins 0 and 1) by conversation number: window value ~ own pattern * conversation number,
    person-clustered SEs (own pattern as in exp2_minutes).
  3 attrition: total number of calls as covariate; repeat on people with 5 or more calls only (min_calls=5).
  People with 3 or more eligible calls only.
FIXED RULES (R6; the analysis plan; written before any simulation was run; not changed after seeing results)
  Simulation on the CANDOR main-cohort LAYOUT (calls per person, partners, day offsets, windows per call; values invented).
  Person-call mean = person effect (var 0.5) + partner effect (0.05) + call state (0.2) + window noise (0.3 / windows) + planted terms:
  conversation-number slope 0.05 per step (change settings), level shift 0.10 per extra call of the person (attrition settings).
  Settings: no_change, change, attrition_no_change, attrition_change. 200 datasets each, seeds SeedSequence([20261204, setting, replicate]).
  Detected = |z| > 1.96 for the conversation-number coefficient of the FULL model (fast estimator reported alongside).
  Pass: change settings detected >= 80% (both); no-change settings falsely detected <= 10% (both).
  Information only: the fast estimator without the total-calls covariate under attrition; the fast estimator; the 5-or-more-calls repeat.
Usage   python src/exp4_practice.py sim [--repeat N]
"""
from __future__ import annotations
import csv
import multiprocessing as mp
import sys
import time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import par  # noqa: E402

SEED = 20261204
REPS = 200
MIN_CALLS = 3
CAP = 5
VP, VQ, VS, VE = 0.5, 0.05, 0.2, 0.3
SLOPE, ATTR = 0.05, 0.10
POWER_MIN, FALSE_MAX = 0.80, 0.10
SETTINGS = [("no_change", 0.0, 0.0), ("change", SLOPE, 0.0), ("attrition_no_change", 0.0, ATTR), ("attrition_change", SLOPE, ATTR)]


# ----------------------------------------------------------------------------------------------- data
def build_calls(person, partner, conv, day, n_win, min_calls=MIN_CALLS):
    """Person-call table for people with >= min_calls calls. Returns dict of arrays sorted by person then day."""
    person, partner, conv, day, n_win = (np.asarray(a) for a in (person, partner, conv, day, n_win))
    cnt = np.bincount(np.unique(person, return_inverse=True)[1])
    _, pinv = np.unique(person, return_inverse=True)
    keep = cnt[pinv] >= min_calls
    person, partner, conv, day, n_win = person[keep], partner[keep], conv[keep], day[keep].astype(float), n_win[keep]
    _, p = np.unique(person, return_inverse=True)
    order = np.lexsort((conv, day, p))
    p, partner, conv, day, n_win = p[order], partner[order], conv[order], day[order], n_win[order]
    n = np.bincount(p)
    start = np.cumsum(n) - n
    rank = np.arange(p.size) - start[p] + 1
    prev = np.r_[np.nan, day[:-1]]
    gap = day - prev
    gap[rank == 1] = np.nan
    mean_gap = np.bincount(p, np.nan_to_num(gap)) / np.maximum(n - 1, 1)
    gap = np.where(np.isnan(gap), mean_gap[p], gap)
    return dict(person=p, partner=partner, conv=conv, day=day, n_win=n_win, convn=np.minimum(rank, CAP).astype(float),
                gap=gap, ncalls=n[p].astype(float), n_people=int(p.max() + 1))


def design(D):
    X = np.column_stack([np.ones(D["person"].size), D["convn"], D["gap"], (D["day"] - D["day"].mean()) / D["day"].std(),
                         D["ncalls"] - D["ncalls"].mean()])
    return X


# ----------------------------------------------------------------------------------------------- estimators
def ols_cluster(X, y, cluster):
    """OLS with cluster-robust (CR1) SEs. Returns beta, se."""
    XtX_inv = np.linalg.pinv(X.T @ X)
    beta = XtX_inv @ X.T @ y
    e = y - X @ beta
    _, c = np.unique(cluster, return_inverse=True)
    G = c.max() + 1
    s = np.zeros((G, X.shape[1]))
    np.add.at(s, c, X * e[:, None])
    n, k = X.shape
    V = XtX_inv @ (s.T @ s) @ XtX_inv * (G / (G - 1)) * ((n - 1) / (n - k))
    return beta, np.sqrt(np.diag(V))


def fit_fast(D, y, use_ncalls=True, subset=None):
    X = design(D)
    cols = [0, 1, 2, 3] + ([4] if use_ncalls else [])
    s = np.ones(y.size, bool) if subset is None else subset
    beta, se = ols_cluster(X[s][:, cols], y[s], D["person"][s])
    return float(beta[1]), float(se[1])


def fit_full(D, y, use_ncalls=True):
    """Crossed mixed model (1|person) + (1|partner), REML. Returns conversation-number coefficient and SE."""
    import warnings
    import pandas as pd
    import statsmodels.formula.api as smf
    df = pd.DataFrame(dict(y=y, convn=D["convn"], gap=D["gap"], dayz=(D["day"] - D["day"].mean()) / D["day"].std(),
                           nc=D["ncalls"] - D["ncalls"].mean(), p=D["person"], q=D["partner"], g=1))
    form = "y ~ convn + gap + dayz" + (" + nc" if use_ncalls else "")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        md = smf.mixedlm(form, df, groups="g", re_formula="0", vc_formula={"p": "0 + C(p)", "q": "0 + C(q)"})
        r = md.fit(reml=True, method="lbfgs")
    return float(r.params["convn"]), float(r.bse["convn"])


def early_selfmatch_by_conv(own, y, convn, minute, person, max_minute=6.0):
    """Step 2: windows in the first 6 minutes; y ~ 1 + own + convn + own:convn, person-clustered SEs.
    Returns (interaction coefficient, se). Windows with undefined own pattern are dropped."""
    s = (minute < max_minute) & np.isfinite(own)
    X = np.column_stack([np.ones(s.sum()), own[s], convn[s], own[s] * convn[s]])
    beta, se = ols_cluster(X, y[s], person[s])
    return float(beta[3]), float(se[3])


# ----------------------------------------------------------------------------------------------- simulation
def simulate_values(rng, D, slope, attr):
    P = D["n_people"]
    _, q = np.unique(D["partner"], return_inverse=True)
    y = (rng.normal(0, np.sqrt(VP), P)[D["person"]] + rng.normal(0, np.sqrt(VQ), q.max() + 1)[q]
         + rng.normal(0, np.sqrt(VS), D["person"].size) + slope * D["convn"]
         + attr * (D["ncalls"] - D["ncalls"].mean())
         + rng.normal(0, np.sqrt(VE / np.maximum(D["n_win"], 1)), D["person"].size))
    return y


def load_calls():
    import polars as pl
    d = pl.read_parquet(ROOT / "data/derived/layout_candor_main.parquet")
    return build_calls(d["person"].to_numpy(), d["partner"].to_numpy(), d["conv"].to_numpy(), d["day"].to_numpy(),
                       d["n_win"].to_numpy())


_G = {}


def _init(D):
    _G["D"] = D


def run_one(task):
    si, rep = task
    D = _G["D"]
    name, slope, attr = SETTINGS[si]
    rng = np.random.default_rng(np.random.SeedSequence([SEED, si, rep]))
    y = simulate_values(rng, D, slope, attr)
    t0 = time.time()
    bf, sf = fit_full(D, y)
    t_full = time.time() - t0
    t0 = time.time()
    ba, sa = fit_fast(D, y)
    t_fast = time.time() - t0
    bn, sn = fit_fast(D, y, use_ncalls=False)
    b5, s5 = fit_fast(D, y, subset=D["ncalls"] >= 5)
    return dict(si=si, bf=bf, zf=bf / sf, ba=ba, za=ba / sa, zn=bn / sn, z5=b5 / s5,
                t_full=t_full, t_fast=t_fast)


def run_sim(reps=REPS, repeat=0, out=None):
    D = load_calls()
    nw, mn = par.workers()
    rows = []

    def add(setting, metric, value, threshold="", result="", note=""):
        rows.append(dict(setting=setting, metric=metric, value=value if isinstance(value, str) else round(float(value), 4),
                         threshold=threshold, result=result, reps=reps, notes=note))
    add("layout", "people_with_3plus_calls", D["n_people"])
    add("layout", "person_calls", D["person"].size)
    add("layout", "people_with_5plus_calls", int(np.unique(D["person"][D["ncalls"] >= 5]).size))
    ok_all = True
    for si, (name, slope, attr) in enumerate(SETTINGS):
        t0 = time.time()
        tasks = par.guarded(((si, r) for r in range(reps)), mn)
        with mp.Pool(nw, initializer=_init, initargs=(D,)) as pool:
            res = list(pool.imap(run_one, tasks, chunksize=2))
        print(name, f"{time.time() - t0:.0f}s", flush=True)
        det = float(np.mean([abs(r["zf"]) > 1.96 for r in res]))
        if slope:
            ok = det >= POWER_MIN
            add(name, "change_detected_share_full_model", det, f">={POWER_MIN}", "PASS" if ok else "FAIL")
        else:
            ok = det <= FALSE_MAX
            add(name, "false_detection_share_full_model", det, f"<={FALSE_MAX}", "PASS" if ok else "FAIL")
        ok_all &= ok
        add(name, "slope_estimate_mean_full_model", np.mean([r["bf"] for r in res]), "information only", "info",
            f"planted {slope}")
        add(name, "detected_share_fast_estimator", np.mean([abs(r["za"]) > 1.96 for r in res]), "information only", "info",
            "OLS with person-clustered SEs")
        add(name, "detected_share_fast_without_total_calls_covariate", np.mean([abs(r["zn"]) > 1.96 for r in res]),
            "information only", "info", "attrition covariate left out")
        add(name, "detected_share_fast_people_with_5plus_calls", np.mean([abs(r["z5"]) > 1.96 for r in res]),
            "information only", "info", "repeat on people with 5 or more calls")
        add(name, "full_fit_seconds_median", np.median([r["t_full"] for r in res]), "information only", "info")
        add(name, "fast_fit_seconds_median", np.median([r["t_fast"] for r in res]), "information only", "info")
    add("all", "R6_overall", "", "all four rules", "PASS" if ok_all else "FAIL", f"repeat_number={repeat}")
    cols = ["setting", "metric", "value", "threshold", "result", "reps", "notes"]
    with open(out or ROOT / "pilot_v2/simulation_exp4.csv", "w", newline="") as fh:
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
        sys.exit("usage: exp4_practice.py sim [--repeat N]")
