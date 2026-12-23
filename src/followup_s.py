"""Follow-up S (research plan 15f, amended by 15g; added after the main results, after Review 1): error rates of the 0.90 equivalence rule.
INVENTED data only on the CANDOR main layout (no feature value and no text is read). One series at a time, planted first-stretch shortfall:
person weight 1 - d in bin 0 and 1 in bins 1..10, d = 0, 0.05, 0.10, 0.20 of the later level. 200 datasets per setting, each with the full crossed model
per bin, 200 within-call shuffles and 1,000 person re-draws (copy-specific partner codes). Rates per setting: (i) lower end of the 95% ratio interval
(beta_0 / mean(beta_1..10)) at least 0.90; (ii) C lower end above 0; (iii) C lower end above 0 and shuffle p (uncorrected) at most 0.05.
Validation from the same fits: the follow-up A rise rule at d = 0. Seeds: SeedSequence([20270101, 83, setting, dataset, r]).
Usage: python src/followup_s.py [--reps N] [--boot N] [--shuffle N] [--out DIR]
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
import par  # noqa: E402
import exp2_minutes as e2  # noqa: E402
import followup_a as fa  # noqa: E402
SEED_S = 20270101
CODE_S = 83
D_LEVELS = [0.0, 0.05, 0.10, 0.20]
RATIO_MARGIN = 0.90
OUT = ROOT / "outputs/tables/followups"
LABEL = "added after the main results"
_G = {}
def _init(W):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    _G["W"] = W
def weights(n_bins, d):
    """Built-in self-match weight: 1 - d in bin 0, 1 in every later bin."""
    a = np.ones(n_bins)
    a[0] = 1.0 - d
    return a
def rng_for(setting, dataset, r):
    return np.random.default_rng(np.random.SeedSequence([SEED_S, CODE_S, setting, dataset, r]))
def simulate_s(rng, W, d):
    """Same invented-value generator as follow-up A (simulate_a), with the first-stretch-only weight."""
    P, nc = W["n_people"], W["n_calls"]
    a = weights(W["n_bins"], d)
    theta = rng.normal(0, np.sqrt(e2.VP), P)
    state = rng.normal(0, np.sqrt(e2.VS), nc)
    _, cinv = np.unique(W["conv"], return_inverse=True)
    conv = rng.normal(0, np.sqrt(e2.VC), cinv.max() + 1)
    return a[W["bin"]] * theta[W["person"]] + state[W["call"]] + conv[cinv] + rng.normal(0, np.sqrt(e2.VE), W["person"].size)
def first_vs_later(beta):
    """(beta_0, later level = mean(beta_1..), C = later - beta_0) for coefficient vectors [..., B]."""
    beta = np.asarray(beta, float)
    later = beta[..., 1:].mean(axis=-1)
    return beta[..., 0], later, later - beta[..., 0]
def pct(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return (float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))) if x.size else (np.nan, np.nan)
def decide(beta_pt, shuf_beta, boot_beta, rise_pt=None, shuf_rise=None, boot_rise=None):
    """Decision quantities for one dataset. beta_pt [B]; shuf_beta [n_shuffle, B]; boot_beta [n_boot, B] (nan rows = failed re-draws).
    Ratio defined only if the later level is above 0.10 in at least 97.5% of the finite re-draws (12f G2)."""
    f, lat, C = first_vs_later(beta_pt)
    fb, lb, Cb = first_vs_later(boot_beta)
    _, _, Cs = first_vs_later(shuf_beta)
    fin = np.isfinite(Cb)
    share_pos = float((lb[fin] > 0.10).mean()) if fin.any() else np.nan
    defined = bool(np.isfinite(share_pos) and share_pos >= 0.975)
    ratio_lo, ratio_hi = pct(fb[fin] / lb[fin]) if defined else (np.nan, np.nan)
    clo, chi = pct(Cb)
    p = (1 + int((Cs[np.isfinite(Cs)] >= C).sum())) / (1 + Cs.size)
    out = dict(beta_first=float(f), later_level=float(lat), ratio=float(f / lat) if lat > 0 else np.nan, ratio_defined=defined,
               ratio_lo=ratio_lo, ratio_hi=ratio_hi, rule_090=bool(defined and ratio_lo >= RATIO_MARGIN), contrast_C=float(C), C_lo=clo, C_hi=chi,
               C_p_shuffle=float(p), C_lo_above_0=bool(clo > 0), buildup_both=bool(clo > 0 and p <= 0.05), boot_valid=int(fin.sum()))
    if rise_pt is not None:
        rlo, rhi = pct(boot_rise)
        rp = (1 + int((np.asarray(shuf_rise)[np.isfinite(shuf_rise)] >= rise_pt).sum())) / (1 + len(shuf_rise))
        out.update(rise=float(rise_pt), rise_lo=rlo, rise_hi=rhi, rise_p_shuffle=float(rp), rise_lo_above_0=bool(rlo > 0),
                   rise_detected=bool(rlo > 0 and rp <= 0.05))
    return out
def analyze_s(W, y, setting, dataset, n_shuffle, n_boot):
    """Full crossed model per bin (as `exp2_minutes.analyze_full`): point curve, shuffles, person re-draws; one generator per replicate."""
    import crossed_reml as cr
    assert n_shuffle <= 200, "seed roles: r = 1..200 shuffles, 201.. re-draws (plan 15g)"
    own = e2.patterns(W, y)[0]
    ok = np.isfinite(own)
    Wk = {k: (v[ok] if isinstance(v, np.ndarray) and v.ndim == 1 and v.size == ok.size else v) for k, v in W.items()}
    yk, ok_own = y[ok], own[ok]
    B = Wk["n_bins"]
    rows = [np.where(Wk["bin"] == b)[0] for b in range(B)]
    xmat = lambda r: np.column_stack([np.ones(r.size), ok_own[r]])
    facs = lambda r, person=None, partner=None: [Wk["person"][r] if person is None else person, Wk["partner"][r] if partner is None else partner, Wk["conv"][r]]
    designs = [cr.Crossed(xmat(r), facs(r)) for r in rows]
    fits = [d.fit(yk[r]) for d, r in zip(designs, rows)]
    beta_pt = np.array([f["beta"][1] for f in fits])
    se_pt = np.array([f["se"][1] for f in fits])
    th = [f["theta"] for f in fits]
    rise_pt = e2.plateau_rise(beta_pt, se_pt)[1]
    sb, sr = [], []
    for k in range(n_shuffle):
        ysh = e2.shuffle_within_calls(Wk, yk, rng_for(setting, dataset, 1 + k))
        bb, ss = [], []
        for d, r, t in zip(designs, rows, th):
            f = d.fit(ysh[r], start=t)
            bb.append(f["beta"][1]); ss.append(f["se"][1])
        sb.append(bb); sr.append(e2.plateau_rise(np.array(bb), np.array(ss))[1])
    P = Wk["n_people"]
    prow = [np.argsort(Wk["person"][r], kind="stable") for r in rows]
    pst = [np.searchsorted(Wk["person"][r][o], np.arange(P)) for r, o in zip(rows, prow)]
    pln = [np.bincount(Wk["person"][r], minlength=P) for r in rows]
    qmax = int(Wk["partner"].max()) + 1
    bbeta, brise, failed = [], [], 0
    for k in range(n_boot):
        rng = rng_for(setting, dataset, 201 + k)
        pick = rng.integers(0, P, P)
        copy = e2.copy_number(pick, P)
        bb, ss = [], []
        for r, o, st, ln, t in zip(rows, prow, pst, pln, th):
            lens = ln[pick]
            tot = lens.sum()
            if tot < 10:
                bb.append(np.nan); ss.append(np.nan); continue
            idx = r[o][np.repeat(st[pick], lens) + (np.arange(tot) - np.repeat(np.cumsum(lens) - lens, lens))]
            newp = np.repeat(np.arange(P), lens)
            newq = Wk["partner"][idx] + np.repeat(copy, lens) * qmax
            try:
                f = cr.Crossed(xmat(idx), facs(idx, newp, newq)).fit(yk[idx], start=t)
            except (TypeError, np.linalg.LinAlgError):
                failed += 1
                bb.append(np.nan); ss.append(np.nan); continue
            bb.append(f["beta"][1]); ss.append(f["se"][1])
        bbeta.append(bb)
        brise.append(e2.plateau_rise(np.array(bb), np.array(ss))[1] if np.isfinite(bb).all() else np.nan)
    out = decide(beta_pt, np.array(sb), np.array(bbeta), rise_pt, np.array(sr), np.array(brise))
    out["failed_redraw_fits"] = failed
    return out
def run_task(task):
    setting, dataset, n_shuffle, n_boot = task
    y = simulate_s(rng_for(setting, dataset, 0), _G["W"], D_LEVELS[setting])
    t0 = time.time()
    res = analyze_s(_G["W"], y, setting, dataset, n_shuffle, n_boot)
    res.update(setting=setting, dataset=dataset, seconds=time.time() - t0)
    return res
def summarize_setting(sub, d):
    """One output row from the per-dataset results of one setting."""
    n = len(sub)
    row = dict(d_shortfall_of_later_level=d, datasets=n)
    for name, key in (("rule_090_excludes_buildup_over_10pct", "rule_090"), ("C_lower_end_above_0", "C_lo_above_0"), ("both_buildup_criteria", "buildup_both")):
        k = int(sum(bool(x[key]) for x in sub))
        lo, hi = fa.wilson(k, n)
        row.update({name + "_n": k, name + "_share": round(k / n, 4), name + "_ci_low": round(lo, 4), name + "_ci_high": round(hi, 4)})
    row.update(ratio_undefined_n=int(sum(not x["ratio_defined"] for x in sub)),
               mean_ratio=round(float(np.mean([x["ratio"] for x in sub])), 4), mean_ratio_lower_end=round(float(np.nanmean([x["ratio_lo"] for x in sub])), 4),
               mean_C=round(float(np.mean([x["contrast_C"] for x in sub])), 4), mean_C_lower_end=round(float(np.mean([x["C_lo"] for x in sub])), 4),
               C_p_shuffle_at_most_005_share=round(float(np.mean([x["C_p_shuffle"] <= 0.05 for x in sub])), 4),
               rise_interval_above_0_share=round(float(np.mean([x["rise_lo_above_0"] for x in sub])), 4),
               rise_rule_detected_share=round(float(np.mean([x["rise_detected"] for x in sub])), 4),
               failed_redraw_fits=int(sum(x["failed_redraw_fits"] for x in sub)), median_seconds_per_dataset=round(float(np.median([x["seconds"] for x in sub])), 1),
               label=LABEL)
    return row
def validate_d0(row):
    """Follow-up A reference at d = 0: re-draw interval of the rise above 0 in 0.01 of datasets; tolerance 3 x sqrt(2 x 0.01 x 0.99 / 200)."""
    tol = 3 * np.sqrt(0.01 * 0.99 / 200 + 0.01 * 0.99 / row["datasets"])
    gap = abs(row["rise_interval_above_0_share"] - 0.01)
    return dict(reference_share=0.01, observed_share=row["rise_interval_above_0_share"], tolerance=round(float(tol), 4), passed=bool(gap <= tol))
WORK = ROOT / "data/derived/followup_s"
SWAP_LIMIT_GB = 5.0
def swap_used_gb():
    return par.swap_used_gb()
def ckpt(work, si, k):
    return work / f"ds_{si}_{k}.json"
def run_task_ckpt(task):
    """One dataset = one chunk: result written to its own file (atomic rename), so a stopped run resumes from the files."""
    si, k, ns, nb, work = task
    res = run_task((si, k, ns, nb))
    tmp = ckpt(work, si, k).with_suffix(".tmp")
    tmp.write_text(json.dumps(res, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    tmp.rename(ckpt(work, si, k))
    return si, k
def pending_tasks(reps, ns, nb, work, base_swap, status):
    """Yield tasks not yet checkpointed; pause (never stop) while memory is low or swap has grown more than SWAP_LIMIT_GB above the start."""
    nw, mn = par.workers()
    paused = False
    for si in range(len(D_LEVELS)):
        for k in range(reps):
            if ckpt(work, si, k).exists():
                continue
            while True:
                grow = swap_used_gb() - base_swap
                if grow <= SWAP_LIMIT_GB and par.free_gb() >= mn:
                    break
                if not paused:
                    status("paused", f"swap +{grow:.1f} GB or low free memory")
                    paused = True
                time.sleep(30)
            paused = False
            yield (si, k, ns, nb, work)
def run(reps, n_shuffle, n_boot, out, work=WORK):
    W = e2.load_windows()
    nw, mn = par.workers()
    work.mkdir(parents=True, exist_ok=True)
    base_swap = swap_used_gb()
    t0 = time.time()
    total = reps * len(D_LEVELS)
    def status(state, note=""):
        n_done = len(list(work.glob("ds_*.json")))
        (work / "run_status.json").write_text(json.dumps(dict(state=state, note=note, datasets_done=n_done, datasets_total=total,
                                                              elapsed_this_session_s=round(time.time() - t0), swap_used_gb=round(swap_used_gb(), 2),
                                                              swap_at_start_gb=round(base_swap, 2), free_gb=round(par.free_gb(), 1),
                                                              updated=time.strftime("%Y-%m-%d %H:%M:%S")), indent=1))
    status("running")
    with mp.get_context("spawn").Pool(nw, initializer=_init, initargs=(W,)) as pool:
        for i, _ in enumerate(pool.imap_unordered(run_task_ckpt, pending_tasks(reps, n_shuffle, n_boot, work, base_swap, status), chunksize=1)):
            status("running")
            print("done", ckpt_count(work), "of", total, f"{time.time() - t0:.0f}s", flush=True)
    status("finished")
    allr = [json.loads(ckpt(work, si, k).read_text()) for si in range(len(D_LEVELS)) for k in range(reps)]
    rows = [summarize_setting([x for x in allr if x["setting"] == si], d) for si, d in enumerate(D_LEVELS)]
    fa.write_csv(out / "followup_S_equivalence_rates.csv", rows)
    keys = ["ratio", "ratio_lo", "ratio_hi", "contrast_C", "C_lo", "C_hi", "C_p_shuffle", "rise", "rise_lo", "rise_hi", "rise_p_shuffle"]
    fa.write_csv(out / "followup_S_per_dataset.csv", [dict(d_shortfall_of_later_level=D_LEVELS[x["setting"]], dataset=x["dataset"],
                  **{k: round(float(x[k]), 5) for k in keys}, ratio_defined=int(x["ratio_defined"]), rule_090=int(x["rule_090"]), C_lo_above_0=int(x["C_lo_above_0"]),
                  buildup_both=int(x["buildup_both"]), rise_detected=int(x["rise_detected"]), boot_valid=x["boot_valid"]) for x in allr])
    val = validate_d0(rows[0])
    print("validation d=0", val, flush=True)
    return dict(layout=dict(people=W["n_people"], person_calls=W["n_calls"], windows=int(W["person"].size), bins=W["n_bins"]), workers=nw,
                compute_seconds_summed_over_datasets=round(sum(x["seconds"] for x in allr)), validation_d0=val)
def ckpt_count(work):
    return len(list(work.glob("ds_*.json")))
if __name__ == "__main__":
    arg = lambda k, d: type(d)(sys.argv[sys.argv.index(k) + 1]) if k in sys.argv else d
    out = Path(arg("--out", str(OUT)))
    reps, ns, nb = arg("--reps", 200), arg("--shuffle", 200), arg("--boot", 1000)
    t0 = time.time()
    info = run(reps, ns, nb, out)
    info.update(step="15f/15g follow-up S equivalence-rule error rates", datasets_per_setting=reps, shuffles=ns, redraws=nb,
                seed=f"SeedSequence([{SEED_S}, {CODE_S}, setting, dataset, r])", d_levels=D_LEVELS, runtime_seconds=round(time.time() - t0),
                versions=fa.versions(), code_hashes=fa.sha(__file__, HERE / "exp2_minutes.py", HERE / "crossed_reml.py"), label=LABEL,
                OMP_NUM_THREADS=os.environ.get("OMP_NUM_THREADS"))
    fa.append_manifest(info, out)
    print(json.dumps(info))
