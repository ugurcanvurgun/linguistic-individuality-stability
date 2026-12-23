"""Follow-up A (research plan section 12e; added after the main results): smallest detectable rise, on INVENTED data only,
plus the precision check for follow-up D (section 12e D).
Layout only (who has how many calls, partners, windows per call, minute tags) comes from data/derived/layout_candor_main.parquet;
no feature value and no text is read. Values are invented.
A. Set-up of re-pilot R4 repeat 2 (src/exp2_minutes.py): CANDOR main layout, bins 0..10 (minutes 0-33), full crossed mixed model with
   200 shuffles and 200 person re-draws (copy-specific partner codes), same detection rule (re-draw interval of the rise above 0 AND
   shuffle p <= 0.05), planted variances VP 1.0, VS 0.1, VC 0.1, VE 0.3. Built-in self-match weight a(bin) = min(1, (1 - r) + r * bin / 4)
   for r = 0.05, 0.10, 0.20; r = 0 is the no-rise reference (a = 1 in every bin). 200 datasets per setting; seeds
   SeedSequence([20261230, setting, replicate]) with setting 0,1,2,3 for r = 0, 0.05, 0.10, 0.20. No pass/fail rule.
D precision check. Same layout, stretches of 100 own words (positions are cumulative own words; a call with n_win 250-word windows
   is taken to hold 250 * n_win own words), invented values with the built-in weight a(w) = min(1, a0 + (1 - a0) * w / L) for L = 300 and
   1,000 words (a0 = 0.1 as in R4; extra setting a0 = 0.8, the r = 0.20 size). Variances as above except the stretch noise VE = 0.75 (0.3 * 250 / 100,
   the counting-noise scaling). Estimator = the one defined in 12e D item 3: crossed model y ~ own pattern x natural cubic spline of position
   (positions scaled to thousands of words inside the basis; 4 interior knots at the 5, 15, 35, 65 percent quantiles of position, boundary knots at the minimum and maximum; knot rule written
   here before any run, never tuned) + spline of position main effect + (1|person) + (1|partner) + (1|conversation); the later level =
   mean fitted match over positions of 1,500 own words and more; words to 90% = first position on a grid (every 10 words) where the fitted
   curve reaches 90% of the later level. True value = the first position where the built-in weight reaches 90% of its later level (1).
   200 datasets per setting (point estimate), and a 100-re-draw interval on the first 20 datasets per setting. No pass/fail rule.
Usage: python src/followup_a.py {a|d} [--reps N] [--boot N] [--shuffle N] [--out DIR]
"""
from __future__ import annotations
import csv
import hashlib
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
import par  # noqa: E402
import exp2_minutes as e2  # noqa: E402
SEED_A = 20261230
R_LEVELS = [0.0, 0.05, 0.10, 0.20]
VP, VS, VC = e2.VP, e2.VS, e2.VC
OUT = ROOT / "outputs/tables/followups"
LABEL = "added after the main results"
# ------------------------------------------------------------------------------------------------ A
_G = {}
def _init_a(W):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    _G["W"] = W
def weight_a(n_bins, r):
    return np.ones(n_bins) if r == 0 else np.minimum(1.0, (1 - r) + r * np.arange(n_bins) / e2.PLANT_BIN)
def simulate_a(rng, W, r):
    P, nc = W["n_people"], W["n_calls"]
    a = weight_a(W["n_bins"], r)
    theta = rng.normal(0, np.sqrt(VP), P)
    state = rng.normal(0, np.sqrt(VS), nc)
    _, cinv = np.unique(W["conv"], return_inverse=True)
    conv = rng.normal(0, np.sqrt(VC), cinv.max() + 1)
    return a[W["bin"]] * theta[W["person"]] + state[W["call"]] + conv[cinv] + rng.normal(0, np.sqrt(e2.VE), W["person"].size)
def run_a(task):
    si, rep, n_shuffle, n_boot = task
    W = _G["W"]
    ss = np.random.SeedSequence([SEED_A, si, rep]).spawn(2)
    y = simulate_a(np.random.default_rng(ss[0]), W, R_LEVELS[si])
    t0 = time.time()
    res = e2.analyze_full(W, y, np.random.default_rng(ss[1]), n_shuffle, n_boot, partner_copies=True)
    return dict(si=si, rep=rep, detected=res["detected"], boot_above_zero=bool(res["rise_lo"] > 0), p_shuffle=res["p_shuffle"],
                rise=res["rise"], rise_lo=res["rise_lo"], rise_hi=res["rise_hi"], plateau=res["plateau"],
                failed=res["boot_failed_fits"], seconds=time.time() - t0)
def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h
def sim_a(reps, n_shuffle, n_boot, out):
    W = e2.load_windows()
    nw, mn = par.workers()
    allr, times = [], {}
    for si, r in enumerate(R_LEVELS):
        t0 = time.time()
        with mp.Pool(nw, initializer=_init_a, initargs=(W,)) as pool:
            res = list(pool.imap(run_a, par.guarded(((si, k, n_shuffle, n_boot) for k in range(reps)), mn), chunksize=1))
        times[si] = time.time() - t0
        allr += res
        print("r", r, f"{times[si]:.0f}s", "detected", np.mean([x["detected"] for x in res]), flush=True)
    rows = []
    for si, r in enumerate(R_LEVELS):
        sub = [x for x in allr if x["si"] == si]
        k = sum(x["detected"] for x in sub)
        lo, hi = wilson(k, len(sub))
        rows.append(dict(r_built_in_rise=r, datasets=len(sub), detected=k, detected_share=round(k / len(sub), 4),
                         share_ci_low=round(lo, 4), share_ci_high=round(hi, 4),
                         redraw_interval_above_zero_share=round(float(np.mean([x["boot_above_zero"] for x in sub])), 4),
                         shuffle_p_below_005_share=round(float(np.mean([x["p_shuffle"] <= 0.05 for x in sub])), 4),
                         mean_estimated_rise=round(float(np.mean([x["rise"] for x in sub])), 4),
                         mean_plateau_bin=round(float(np.mean([x["plateau"] for x in sub])), 3),
                         failed_redraw_fits=int(sum(x["failed"] for x in sub)),
                         median_seconds_per_dataset=round(float(np.median([x["seconds"] for x in sub])), 1),
                         label=LABEL))
    write_csv(out / "followup_A_smallest_rise.csv", rows)
    write_csv(out / "followup_A_per_dataset.csv", [dict(r_built_in_rise=R_LEVELS[x["si"]], replicate=x["rep"], detected=int(x["detected"]),
                                                       rise=round(x["rise"], 5), rise_lo=round(x["rise_lo"], 5), rise_hi=round(x["rise_hi"], 5),
                                                       p_shuffle=round(x["p_shuffle"], 5), plateau_bin=x["plateau"]) for x in allr])
    return dict(layout=dict(people=W["n_people"], person_calls=W["n_calls"], windows=int(W["person"].size), bins=W["n_bins"]),
                workers=nw, seconds_per_setting={str(R_LEVELS[k]): round(v) for k, v in times.items()})
# ------------------------------------------------------------------------------------------------ D precision
KNOT_Q = (0.05, 0.15, 0.35, 0.65)
LATER_FROM = 1500
GRID = np.arange(50, 4000, 10.0)
def ns_basis(x, knots):
    """Natural cubic spline basis (Hastie, Tibshirani, Friedman 2009, eq. 5.4-5.5), K = len(knots) functions: 1, x, N_3..N_K."""
    x = np.asarray(x, float) / 1000.0           # positions in thousands of words: keeps the cubic columns well conditioned
    knots = np.asarray(knots, float) / 1000.0
    K = len(knots)
    def d(k):
        return (np.maximum(x - knots[k], 0) ** 3 - np.maximum(x - knots[-1], 0) ** 3) / (knots[-1] - knots[k])
    cols = [np.ones_like(x), x]
    for k in range(K - 2):
        cols.append(d(k) - d(K - 2))
    return np.column_stack(cols)
def d_layout():
    import polars as pl
    d = pl.read_parquet(ROOT / "data/derived/layout_candor_main.parquet")
    nwin = d["n_win"].to_numpy()
    k = nwin * 250 // 100                       # 100-word stretches per call
    call = np.repeat(np.arange(d.height), k)
    pos = np.concatenate([100.0 * (np.arange(n) + 0.5) for n in k])
    _, pc = np.unique(d["person"].to_numpy(), return_inverse=True)
    W = dict(person=pc[call], call=call, conv=d["conv"].to_numpy()[call], partner=d["partner"].to_numpy()[call],
             partner_in=d["partner_in_cohort"].to_numpy()[call], pos=pos, n_people=int(pc.max() + 1), n_calls=int(d.height))
    W["person_orig"] = np.unique(d["person"].to_numpy())
    W["knots"] = np.concatenate([[pos.min()], np.quantile(pos, KNOT_Q), [pos.max()]])
    return W
def d_estimate(W, y, idx=None, newp=None, newq=None, start=None):
    """Words until the fitted match to own pattern first reaches 90% of its later level. Returns (words, theta, curve on GRID)."""
    import crossed_reml as cr
    own = e2.patterns(W, y)[0] if idx is None else W["_own"]
    ok = np.isfinite(own)
    sel = np.where(ok)[0] if idx is None else idx
    B = ns_basis(W["pos"][sel], W["knots"])
    X = np.column_stack([B, B * own[sel][:, None]])              # position main effect (with constant) and own x position
    fac = [W["person"][sel] if newp is None else newp, W["partner"][sel] if newq is None else newq, W["conv"][sel]]
    des = cr.Crossed(X, fac)
    ys = y[sel]
    if start is None:        # two starts, keep the lower REML deviance: the default start can end in a poorer optimum with a flipped sign
        ZtY, XtY, yy = des.Z.T @ ys, des.X.T @ ys, ys @ ys
        cand = [des.fit(ys), des.fit(ys, start=[0.1, 0.4, 0.5])]
        f = min(cand, key=lambda g: des.deviance(g["theta"], ZtY, XtY, yy)[0])
    else:
        f = des.fit(ys, start=start)
    bs = f["beta"][B.shape[1]:]
    curve = ns_basis(GRID, W["knots"]) @ bs
    later = np.mean(ns_basis(np.arange(LATER_FROM, 4000, 10.0), W["knots"]) @ bs)
    hit = np.where(curve >= 0.9 * later)[0]
    words = float(GRID[hit[0]]) if later > 0 and hit.size else np.nan
    return words, f["theta"], curve, later
def d_true(L, a0):
    """First position where a(w) = min(1, a0 + (1 - a0) w / L) reaches 0.9 of its later level (1)."""
    return L * (0.9 - a0) / (1 - a0) if a0 < 0.9 else 0.0
D_SETTINGS = [(300, 0.1), (1000, 0.1), (300, 0.8), (1000, 0.8)]
def _init_d(W):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    _G["W"] = W
def run_d(task):
    si, rep, n_boot = task
    W = _G["W"]
    L, a0 = D_SETTINGS[si]
    ss = np.random.SeedSequence([SEED_A + 1, si, rep]).spawn(2)
    rng = np.random.default_rng(ss[0])
    P, nc = W["n_people"], W["n_calls"]
    a = np.minimum(1.0, a0 + (1 - a0) * W["pos"] / L)
    theta = rng.normal(0, np.sqrt(VP), P)
    state = rng.normal(0, np.sqrt(VS), nc)
    _, cinv = np.unique(W["conv"], return_inverse=True)
    conv = rng.normal(0, np.sqrt(VC), cinv.max() + 1)
    y = a * theta[W["person"]] + state[W["call"]] + conv[cinv] + rng.normal(0, np.sqrt(0.75), W["person"].size)
    t0 = time.time()
    words, th, curve, later = d_estimate(W, y)
    out = dict(si=si, rep=rep, words=words, later=float(later), seconds=time.time() - t0, lo=np.nan, hi=np.nan, boot_n=0)
    if n_boot and rep < 20:
        own = e2.patterns(W, y)[0]
        ok = np.isfinite(own)
        W2 = dict(W, _own=own)
        rows_ok = np.where(ok)[0]
        o = np.argsort(W["person"][rows_ok], kind="stable")
        r_sorted = rows_ok[o]
        st = np.searchsorted(W["person"][r_sorted], np.arange(P))
        ln = np.bincount(W["person"][rows_ok], minlength=P)
        qmax = int(W["partner"].max()) + 1
        rb = np.random.default_rng(ss[1])
        vals = []
        for _ in range(n_boot):
            pick = rb.integers(0, P, P)
            copy = e2.copy_number(pick, P)
            lens = ln[pick]
            tot = lens.sum()
            idx = r_sorted[np.repeat(st[pick], lens) + (np.arange(tot) - np.repeat(np.cumsum(lens) - lens, lens))]
            newp = np.repeat(np.arange(P), lens)
            newq = W["partner"][idx] + np.repeat(copy, lens) * qmax
            try:
                w_, _, _, _ = d_estimate(W2, y, idx=idx, newp=newp, newq=newq, start=th)
            except (TypeError, np.linalg.LinAlgError):
                continue
            vals.append(w_)
        v = np.asarray(vals, float)
        if np.isfinite(v).sum() >= 10:
            out.update(lo=float(np.nanpercentile(v, 2.5)), hi=float(np.nanpercentile(v, 97.5)), boot_n=int(np.isfinite(v).sum()))
    out["seconds"] = time.time() - t0
    return out
def sim_d(reps, n_boot, out):
    W = d_layout()
    nw, mn = par.workers()
    allr, times = [], {}
    for si, (L, a0) in enumerate(D_SETTINGS):
        t0 = time.time()
        with mp.Pool(nw, initializer=_init_d, initargs=(W,)) as pool:
            res = list(pool.imap(run_d, par.guarded(((si, k, n_boot) for k in range(reps)), mn), chunksize=1))
        times[si] = time.time() - t0
        allr += res
        print("D", L, a0, f"{times[si]:.0f}s", flush=True)
    rows = []
    for si, (L, a0) in enumerate(D_SETTINGS):
        sub = [x for x in allr if x["si"] == si]
        w = np.array([x["words"] for x in sub], float)
        tr = d_true(L, a0)
        fin = w[np.isfinite(w)]
        iv = [x for x in sub if np.isfinite(x["lo"])]
        rows.append(dict(built_in_level_reached_at_words=L, start_weight=a0, true_words_to_90pct=round(tr, 1), datasets=len(sub),
                         estimated=int(fin.size), mean_estimate=round(float(fin.mean()), 1), median_estimate=round(float(np.median(fin)), 1),
                         p10=round(float(np.percentile(fin, 10)), 1), p90=round(float(np.percentile(fin, 90)), 1),
                         mean_error=round(float(fin.mean() - tr), 1), sd=round(float(fin.std()), 1),
                         share_within_25pct_of_true=round(float(np.mean(np.abs(fin - tr) <= 0.25 * tr)), 4) if tr > 0 else "",
                         interval_datasets=len(iv),
                         interval_covers_true_share=round(float(np.mean([x["lo"] <= tr <= x["hi"] for x in iv])), 3) if iv else "",
                         interval_median_width=round(float(np.median([x["hi"] - x["lo"] for x in iv])), 1) if iv else "",
                         redraws=n_boot, median_seconds_per_dataset=round(float(np.median([x["seconds"] for x in sub])), 1), label=LABEL))
    write_csv(out / "followup_A_D_precision.csv", rows)
    return dict(layout=dict(people=W["n_people"], person_calls=W["n_calls"], stretches=int(W["person"].size), knots=[round(float(k), 1) for k in W["knots"]]),
                workers=nw, seconds_per_setting={str(D_SETTINGS[k]): round(v) for k, v in times.items()})
def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
def append_manifest(entry, out):
    path = out / "followups_manifest.json"
    cur = json.loads(path.read_text()) if path.exists() else []
    cur.append(entry)
    path.write_text(json.dumps(cur, indent=1))
def versions():
    import importlib.metadata as md
    import platform
    v = {"python": platform.python_version()}
    for p in ("numpy", "scipy", "polars", "scikit-sparse"):
        v[p] = md.version(p)
    return v
def sha(*files):
    return {Path(f).name: hashlib.sha256(Path(f).read_bytes()).hexdigest()[:12] for f in files}
if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    arg = lambda k, d: type(d)(sys.argv[sys.argv.index(k) + 1]) if k in sys.argv else d
    out = Path(arg("--out", str(OUT)))
    t0 = time.time()
    if mode == "a":
        reps, ns, nb = arg("--reps", 200), arg("--shuffle", 200), arg("--boot", 200)
        info = sim_a(reps, ns, nb, out)
        info.update(step="12e A smallest detectable rise", datasets_per_setting=reps, shuffles=ns, redraws=nb, seed=f"SeedSequence([{SEED_A}, setting, replicate])",
                    r_levels=R_LEVELS)
    elif mode == "d":
        reps, nb = arg("--reps", 200), arg("--boot", 100)
        info = sim_d(reps, nb, out)
        info.update(step="12e A precision check for D", datasets_per_setting=reps, redraws_first_20_datasets=nb, seed=f"SeedSequence([{SEED_A + 1}, setting, replicate])")
    else:
        sys.exit(__doc__)
    info.update(runtime_seconds=round(time.time() - t0), versions=versions(), code_hashes=sha(__file__, HERE / "exp2_minutes.py", HERE / "crossed_reml.py"),
                label=LABEL, OMP_NUM_THREADS=os.environ.get("OMP_NUM_THREADS"))
    append_manifest(info, out)
    print(json.dumps(info))
