"""Experiment 1, CANDOR with a PARTNER part (author decision 29 Nov 2026) and its planted-answer check (R5 rule, partner added).
Model   y = intercept + b_conv * conversation_number + b_date * date + (1|person) + (1|partner) + (1|person-call) + stretch residual,
        one row per 500-word stretch; partner = the other speaker's study key (crossed with person); person-call = this conversation for this person.
        Exact crossed REML (src/crossed_reml.py, CHOLMOD). Shares = each variance over the sum of the four variances.
        Person-clustered bootstrap: people resampled with whole histories (each copy a new person and new person-calls); every extra copy of a person
        gets its own partner codes (author decision 29 Nov 2026; the same rule as the Exp 2 bootstrap); partner sharing across people kept.
        Repeat 0 (partner codes kept for every copy) FAILED the no_partner coverage (0.845 < 0.90; copies of one person looked like a shared partner):
        pilot_v2/main_pipeline/simulation_exp1_partner_repeat0.csv. Repeat 1 uses the new rule, rules and seeds unchanged.
Planted-answer check (R5 rule, unchanged; written before any main value is read)
        Layout = data/derived/layout_candor_main.parquet (who talked with whom, when, how many stretches; values invented). 200 datasets per setting,
        200 bootstrap replicates. Settings (person, partner, person-call, residual variance): typical (0.4, 0.1, 0.2, 0.3), no_partner (0.5, 0, 0.2, 0.3),
        large_partner (0.3, 0.3, 0.2, 0.2). Pass: every planted variance recovered within 10% (mean of the REML estimates over datasets; a planted zero
        within 0.05 of the total variance) and the 95% bootstrap interval covers the planted person share in at least 90% of datasets.
        Seeds SeedSequence([20261205, 2, setting, replicate]).
Usage   python src/exp1_partner.py sim [--reps N] [--boot N] [--out FILE] [--repeat N]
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
import crossed_reml as cr  # noqa: E402
import exp2_minutes as e2  # noqa: E402
import exp1_variance as ev  # noqa: E402
import par  # noqa: E402
SEED = 20261205
REPS, BOOT = 200, 200
REL_TOL, ZERO_ABS_TOL, COVERAGE_MIN = ev.REL_TOL, ev.ZERO_ABS_TOL, ev.COVERAGE_MIN
SETTINGS = [("typical", 0.4, 0.1, 0.2, 0.3), ("no_partner", 0.5, 0.0, 0.2, 0.3), ("large_partner", 0.3, 0.3, 0.2, 0.2)]
def _share(f):
    v = np.append(f["var"], f["sigma2"])
    return v / v.sum()
def fit_rows(y, person, partner, call, X, start=None):
    """Crossed REML for rows (arrays of equal length). Returns the variances (person, partner, person-call, residual), shares, beta, flags, theta."""
    f = cr.Crossed(X, [person, partner, call]).fit(y, start=start)
    v = np.append(f["var"], f["sigma2"])
    sh = v / v.sum()
    return dict(vp=v[0], vq=v[1], vs=v[2], ve=v[3], share_p=sh[0], share_q=sh[1], share_s=sh[2], share_e=sh[3], beta=f["beta"], theta=f["theta"],
                converged=f["converged"], boundary=bool(np.any(f["theta"] < 1e-4)))
def bootstrap(y, person, partner, call, X, B, rng, start=None, copies=True):
    """People resampled with replacement, whole histories kept; each copy is a new person with new person-calls. copies=True (author decision
    29 Nov 2026; repeat 1 of the check): every extra copy of a person gets its own partner codes, partner sharing across
    different people kept. copies=False = the rule of repeat 0 (partner codes kept for every copy; failed the no_partner coverage, 0.845)."""
    order = np.argsort(person, kind="stable")
    y, person, partner, call, X = y[order], person[order], partner[order], call[order], X[order]
    P = int(person.max() + 1)
    st = np.searchsorted(person, np.arange(P))
    ln = np.bincount(person, minlength=P)
    out = []
    for _ in range(B):
        pick = rng.integers(0, P, P)
        lens = ln[pick]
        tot = lens.sum()
        idx = np.repeat(st[pick], lens) + (np.arange(tot) - np.repeat(np.cumsum(lens) - lens, lens))
        newp = np.repeat(np.arange(P), lens)
        newc = call[idx] + np.repeat(np.arange(P), lens) * (int(call.max()) + 1)         # a resampled copy of a call is a new person-call
        newq = partner[idx] + np.repeat(e2.copy_number(pick, P), lens) * (int(partner.max()) + 1) if copies else partner[idx]
        out.append(fit_rows(y[idx], newp, newq, newc, X[idx], start=start))
    return out
def design(person, partner, call, convn, day, y):
    """Window rows to arrays: codes for person, partner, person-call and the fixed-effect matrix (intercept, standardised conversation number and date)."""
    zs = lambda v: (v - np.mean(v)) / np.std(v)
    X = np.column_stack([np.ones(len(y)), zs(convn), zs(day)])
    return np.asarray(y, float), person, partner, call, X
# ----------------------------------------------------------------------------------------------- planted-answer check
_G = {}
def _init(lay):
    _G["lay"] = lay
def load_layout():
    import polars as pl
    c = pl.read_parquet(ROOT / "data/derived/layout_candor_main.parquet")
    person = np.unique(c["person"].to_numpy(), return_inverse=True)[1]
    partner = np.unique(c["partner"].to_numpy(), return_inverse=True)[1]
    day = c["day"].to_numpy().astype(float)
    order = np.lexsort((c["conv"].to_numpy(), day, person))
    person, partner, day = person[order], partner[order], day[order]
    nwin = np.maximum(1, c["n_win"].to_numpy()[order] // 2).astype(int)            # 500-word stretches
    cnt = np.bincount(person)
    start = np.cumsum(cnt) - cnt
    convn = np.arange(person.size) - np.repeat(start, cnt) + 1.0
    return person, partner, day, nwin, convn
def simulate(rng, lay, vp, vq, vs, ve):
    person, partner, day, nwin, convn = lay
    sid = np.repeat(np.arange(person.size), nwin)
    ep = rng.normal(0, np.sqrt(vp), person.max() + 1)[person]
    eq = rng.normal(0, np.sqrt(vq), partner.max() + 1)[partner]
    es = rng.normal(0, np.sqrt(vs), person.size)
    y = 10.0 + (ep + eq + es)[sid] + rng.normal(0, np.sqrt(ve), sid.size)
    return design(person[sid], partner[sid], sid, convn[sid], day[sid], y)
def run_one(task):
    si, rep, boot = task
    _, vp, vq, vs, ve = SETTINGS[si]
    rng = np.random.default_rng(np.random.SeedSequence([SEED, 2, si, rep]))
    y, person, partner, call, X = simulate(rng, _G["lay"], vp, vq, vs, ve)
    f = fit_rows(y, person, partner, call, X)
    bs = bootstrap(y, person, partner, call, X, boot, rng, start=f["theta"])
    lo, hi = ev.pct_interval([b["share_p"] for b in bs])
    return dict(vp=f["vp"], vq=f["vq"], vs=f["vs"], ve=f["ve"], share_p=f["share_p"], conv=f["converged"], lo=lo, hi=hi)
def summarise(si, res, reps, secs):
    name, vp, vq, vs, ve = SETTINGS[si]
    tot = vp + vq + vs + ve
    rows = []
    def add(par_, planted, rec, tol, ok, note=""):
        rows.append(dict(layout="candor", setting=name, parameter=par_, planted=round(planted, 6), recovered=round(rec, 6), tolerance=tol, result=ok,
                         reps=reps, notes=note))
    for k, lab, pl_ in (("vp", "between_person_variance", vp), ("vq", "partner_variance", vq), ("vs", "conversation_variance", vs),
                        ("ve", "window_residual_variance", ve)):
        rec = float(np.nanmean([r[k] for r in res]))
        if pl_ == 0:
            add(lab, pl_, rec, f"abs<={ZERO_ABS_TOL}*total", "PASS" if abs(rec) / tot <= ZERO_ABS_TOL else "FAIL", "planted zero")
        else:
            add(lab, pl_, rec, f"rel<={REL_TOL}", "PASS" if abs(rec - pl_) / pl_ <= REL_TOL else "FAIL", "mean of REML estimates")
    lo, hi = np.array([r["lo"] for r in res]), np.array([r["hi"] for r in res])
    c = float(np.mean((lo <= vp / tot) & (vp / tot <= hi)))
    add("ci_coverage_between_share", 0.95, c, f">={COVERAGE_MIN}", "PASS" if c >= COVERAGE_MIN else "FAIL", f"nominal 0.95; mean width {np.mean(hi - lo):.3f}")
    add("fit_converged_share", 1.0, float(np.mean([r["conv"] for r in res])), "information only", "info", f"{secs:.0f}s")
    return rows
def run_sim(reps=REPS, boot=BOOT, out=None, repeat=1):
    lay = load_layout()
    nw, mn = par.workers()
    rows = []
    for si in range(len(SETTINGS)):
        t0 = time.time()
        with mp.Pool(nw, initializer=_init, initargs=(lay,)) as pool:
            res = list(pool.imap(run_one, par.guarded(((si, r, boot) for r in range(reps)), mn), chunksize=2))
        rows += summarise(si, res, reps, time.time() - t0)
        print(SETTINGS[si][0], f"{time.time() - t0:.0f}s", flush=True)
    rule = [r for r in rows if r["result"] in ("PASS", "FAIL")]
    rows.append(dict(layout="all", setting="all", parameter="R5_partner_overall", planted="", recovered="", result="PASS" if all(r["result"] == "PASS" for r in rule) else "FAIL",
                     tolerance="every component within tolerance and coverage >= 0.90 in every setting", reps=reps,
                     notes=f"repeat_number={repeat}; rules passed {sum(r['result'] == 'PASS' for r in rule)} of {len(rule)}; boot={boot}"))
    cols = ["layout", "setting", "parameter", "planted", "recovered", "tolerance", "result", "reps", "notes"]
    with open(out or ROOT / "pilot_v2/main_pipeline/simulation_exp1_partner.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, cols)
        w.writeheader()
        w.writerows(rows)
    return rows
if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["sim"])
    ap.add_argument("--reps", type=int, default=REPS)
    ap.add_argument("--boot", type=int, default=BOOT)
    ap.add_argument("--out")
    ap.add_argument("--repeat", type=int, default=1)
    a = ap.parse_args()
    t0 = time.time()
    run_sim(a.reps, a.boot, a.out, a.repeat)
    print("elapsed_s", round(time.time() - t0, 1))
