"""Follow-up W1, part 2: reproduction check (validation 1), flatness check (validation 2), per-dataset quantities, summaries and the method-choice rules
R1 to R8 of plan 16b (with 17p: settings 9 and 10 enter R2 to R5; 17w: dropped re-draw shares are reported). Command line for src/followup_w1.py.
Rules as written in 16b; no threshold is set here that is not in the plan."""
from __future__ import annotations
import argparse, csv, json, math, os, sys, time
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import followup_w1 as w  # noqa: E402
METHODS = [(s, t) for s in ("M0", "M1", "M2") for t in ("p", "b")]
D_OF = {k: v["d"] for k, v in w.SETTINGS.items()}
FLAT = [0, 3, 6, 7, 9]           # d = 0 (population average flat)
TEN = [2, 5, 10]                 # d = 0.10
POWER = {0.05: [1, 4], 0.10: [2, 5, 10]}
def fvl(beta):
    beta = np.asarray(beta, float)
    later = beta[..., 1:].mean(axis=-1)
    return beta[..., 0], later, later - beta[..., 0]
def pct(x):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    return (float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))) if x.size else (np.nan, np.nan)
def wilson(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h
# ------------------------------------------------------------------------------------------------ validation 1: reproduction of follow-up S
def reproduce_s(work_s=w.ROOT / "data/derived/followup_s", n_sh=200, n_boot=1000):
    import followup_s as fs
    W = e2_windows()
    rows = []
    for si in (0, 2):
        ref = json.loads((Path(work_s) / f"ds_{si}_0.json").read_text())
        y = fs.simulate_s(fs.rng_for(si, 0, 0), W, fs.D_LEVELS[si])
        E = w.Est(W, y, rule_bound=False)
        bt = np.array([E.redrawn(fs.rng_for(si, 0, 201 + k), "M0")[0] for k in range(n_boot)])
        f, lat, C = fvl(E.beta)
        _, _, Cb = fvl(bt)
        lo, hi = pct(Cb)
        for q, mine in (("beta_first", f), ("later_level", lat), ("contrast_C", C), ("C_lo", lo), ("C_hi", hi)):
            rows.append(dict(check="reproduce_S", setting=si, quantity=q, mine=float(mine), S=float(ref[q]), diff=float(mine - ref[q]),
                             ok=bool(abs(mine - ref[q]) <= 1e-6)))
    return rows
def e2_windows():
    import exp2_minutes as e2
    return e2.load_windows()
# ------------------------------------------------------------------------------------------------ per dataset
def per_dataset(r, n_sh_total):
    """Quantities of one dataset for every method; r = the npz of one dataset."""
    pt = r["point"]
    f, lat, C = fvl(pt)
    ratio = f / lat if lat > 0 else np.nan
    _, _, Cs = fvl(r["shuffle"])
    p = (1 + int((Cs[np.isfinite(Cs)] >= C).sum())) / (1 + n_sh_total) if np.isfinite(C) else np.nan
    out = []
    for sc, typ in METHODS:
        if sc not in r:
            continue
        bt = r[sc]
        fb, lb, Cb = fvl(bt)
        fin = np.isfinite(Cb)
        share_pos = float((lb[fin] > 0.10).mean()) if fin.any() else np.nan
        defined = bool(np.isfinite(share_pos) and share_pos >= 0.975)
        Rb = fb[fin] / lb[fin]
        clo, chi = pct(Cb); rlo, rhi = pct(Rb) if defined else (np.nan, np.nan)
        if typ == "b":
            clo, chi = 2 * C - chi, 2 * C - clo
            if defined:
                rlo, rhi = 2 * ratio - rhi, 2 * ratio - rlo
        shift_pos = np.nanmean(bt, axis=0) - pt
        out.append(dict(method=sc + typ, first=float(f), later=float(lat), C=float(C), ratio=float(ratio), C_lo=clo, C_hi=chi,
                        ratio_lo=rlo if defined else np.nan, ratio_hi=rhi if defined else np.nan, ratio_defined=defined, p_shuffle=p,
                        buildup=bool(np.isfinite(clo) and clo > 0 and p <= 0.05), rule_090=bool(defined and rlo >= 0.90),
                        shift_C=float(np.nanmean(Cb) - C), shift_later=float(np.nanmean(lb) - lat),
                        shift_ratio=float(np.nanmean(Rb) - ratio) if defined else np.nan, **{f"shift_p{j + 1}": float(shift_pos[j]) for j in range(w.NPOS)},
                        redraws=int(bt.shape[0]), redraws_dropped=int((~fin).sum()), bound_fits=int(r.get("bound_" + sc, 0)), failed_fits=int(r.get("failed_" + sc, 0))))
    return out
# ------------------------------------------------------------------------------------------------ summaries and rules
def load(work, settings, n_ds):
    D = {}
    for s in settings:
        D[s] = [dict(np.load(w.path_ds(work, s, k), allow_pickle=False)) for k in range(n_ds)]
    return D
def truth(work, settings, n_truth=50):
    T = {}
    for s in settings:
        b = np.array([np.load(Path(work) / f"truth_s{s:02d}_{j:03d}.npz")["point"] for j in range(n_truth)])
        tb = np.nanmean(b, axis=0)
        f, lat, C = fvl(tb)
        T[s] = dict(slopes=tb, first=float(f), later=float(lat), C=float(C), ratio=float(f / lat), sd_C=float(np.nanstd(fvl(b)[2]) / math.sqrt(len(b))))
    return T
def flatness(D, n_sh):
    rows = []
    for s in (0, 3):
        pts = np.array([d["point"] for d in D[s]])
        m, se = np.nanmean(pts, 0), np.nanstd(pts, 0, ddof=1) / math.sqrt(len(pts))
        grand = m.mean()
        ok1 = bool(np.all(np.abs(m - grand) <= 3 * np.sqrt(se ** 2 + (se ** 2).mean() / len(m))))
        sh = np.array([np.nanmean(d["shuffle"], 0) for d in D[s]]); ms = sh.mean(0)
        se_d = np.nanstd(sh - pts, 0, ddof=1) / math.sqrt(len(pts))
        ok2 = bool(np.all(np.abs(ms - m) <= 3 * se_d))
        rows.append(dict(check="flat_point_slopes", setting=s, values=";".join(f"{x:.5f}" for x in m), se=";".join(f"{x:.5f}" for x in se), ok=ok1))
        rows.append(dict(check="shuffle_vs_point", setting=s, values=";".join(f"{x:.5f}" for x in ms - m), se=";".join(f"{x:.5f}" for x in se_d), ok=ok2))
    return rows
def summarize(D, T, n_sh):
    per = {s: [x for d in D[s] for x in per_dataset(d, n_sh)] for s in D}
    rows = []
    for s, lst in per.items():
        for sc, typ in METHODS:
            m = [x for x in lst if x["method"] == sc + typ]
            if not m:
                continue
            n = len(m); t = T[s]
            row = dict(setting=s, method=sc + typ, datasets=n, d=D_OF[s])
            for q in ("first", "later", "C", "ratio"):
                v = np.array([x[q] for x in m]); row[f"bias_{q}"] = float(np.nanmean(v) - t[q]); row[f"bias_{q}_se"] = float(np.nanstd(v, ddof=1) / math.sqrt(n))
            for q in ("C", "ratio"):
                lo = np.array([x[f"{q}_lo"] for x in m]); hi = np.array([x[f"{q}_hi"] for x in m])
                fin = np.isfinite(lo) & np.isfinite(hi)
                k = int(((lo <= t[q]) & (t[q] <= hi))[fin].sum()); nn = int(fin.sum())
                row[f"cover_{q}"] = k / nn if nn else np.nan
                row[f"cover_{q}_lo"], row[f"cover_{q}_hi"] = wilson(k, nn)
                row[f"width_{q}_median"] = float(np.median((hi - lo)[fin])) if nn else np.nan
            for q in ["C", "later", "ratio"] + [f"p{j + 1}" for j in range(w.NPOS)]:
                row[f"shift_{q}"] = float(np.nanmean([x[f"shift_{q}"] for x in m]))
            kb = sum(x["buildup"] for x in m); row["buildup_share"] = kb / n; row["buildup_lo"], row["buildup_hi"] = wilson(kb, n)
            kr = sum(x["rule_090"] for x in m); row["rule090_share"] = kr / n; row["rule090_lo"], row["rule090_hi"] = wilson(kr, n)
            row["ratio_undefined_share"] = sum(not x["ratio_defined"] for x in m) / n
            row["redraws_dropped_share"] = float(sum(x["redraws_dropped"] for x in m) / sum(x["redraws"] for x in m))
            row["bound_fits"] = int(sum(x["bound_fits"] for x in m)); row["failed_fits"] = int(sum(x["failed_fits"] for x in m))
            row["truth_C"], row["truth_ratio"] = t["C"], t["ratio"]
            rows.append(row)
    return per, rows
def choose(rows):
    out, keep = [], {}
    settings = sorted({r["setting"] for r in rows})
    for sc, typ in METHODS:
        mm = sc + typ
        R = {r["setting"]: r for r in rows if r["method"] == mm}
        if not R:
            continue
        why = []
        # R1 (report only)
        r1 = all(abs(R[s]["bias_first"]) <= 0.02 and abs(R[s]["bias_later"]) <= 0.02 and abs(R[s]["bias_C"]) <= 0.02 and abs(R[s]["bias_ratio"]) <= 0.025
                 for s in settings)
        # R2 shift
        if any(abs(R[s][f"shift_{q}"]) > 0.02 for s in settings for q in ["C", "later"] + [f"p{j + 1}" for j in range(w.NPOS)]) or \
                any(np.isfinite(R[s]["shift_ratio"]) and abs(R[s]["shift_ratio"]) > 0.025 for s in settings):
            why.append("R2")
        # R3 coverage over settings x (C, ratio)
        cells = [R[s][f"cover_{q}"] for s in settings for q in ("C", "ratio")]
        if any(np.isfinite(c) and c < 0.89 for c in cells) or sum(np.isfinite(c) and c < 0.92 for c in cells) > 1:
            why.append("R3")
        # R4 error rates
        if any(R[s]["buildup_share"] > 0.08 for s in FLAT if s in R) or any(R[s]["rule090_share"] > 0.05 for s in TEN if s in R):
            why.append("R4")
        # R5 undefined ratio
        if any(R[s]["ratio_undefined_share"] > 0.02 for s in settings):
            why.append("R5")
        width = float(np.mean([R[s]["width_C_median"] for s in settings]))
        drop_max = max(R[s]["redraws_dropped_share"] for s in settings)
        out.append(dict(method=mm, R1_unbiased=r1, out_by=" ".join(why) or "none", mean_width_C=width, max_redraws_dropped_share=drop_max,
                        dropped_over_2pct=bool(drop_max > 0.02),
                        power_010=float(np.mean([R[s]["buildup_share"] for s in POWER[0.10] if s in R])),
                        power_005=float(np.mean([R[s]["buildup_share"] for s in POWER[0.05] if s in R]))))
    alive = [o for o in out if o["out_by"] == "none"]
    if not alive:
        choice, schemes = "R7", []
    else:
        best = min(alive, key=lambda o: o["mean_width_C"])
        m0p = [o for o in alive if o["method"] == "M0p"]
        choice = "M0p" if m0p and best["method"] != "M0p" and best["mean_width_C"] > 0.9 * m0p[0]["mean_width_C"] else best["method"]
        by_scheme = {}
        for o in alive:
            by_scheme.setdefault(o["method"][:2], []).append(o["mean_width_C"])
        schemes = sorted(by_scheme, key=lambda s: min(by_scheme[s]))[:2]
    for o in out:
        o["chosen"] = o["method"] == choice
        pw = o["power_010"]
        o["R8_wording"] = "could not detect" if pw < 0.5 else ("could not reliably detect" if pw < 0.8 else "detects")
    out.append(dict(method="decision", out_by="", chosen=choice, R1_unbiased="", mean_width_C="", max_redraws_dropped_share="", dropped_over_2pct="",
                    power_010="", power_005="", R8_wording="schemes for W2: " + (" ".join(schemes) or "none (R7)")))
    return out
def write_csv(path, rows):
    cols = list(dict.fromkeys(c for r in rows for c in r))
    with open(path, "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=cols); wr.writeheader()
        for r in rows:
            wr.writerow({k: (round(v, 8) if isinstance(v, float) else v) for k, v in r.items()})
# ------------------------------------------------------------------------------------------------ command line
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["validate", "run", "truth", "summarize"])
    ap.add_argument("--settings", type=int, nargs="*", default=list(w.SETTINGS))
    ap.add_argument("--datasets", type=int, default=200)
    ap.add_argument("--shuffles", type=int, default=200)
    ap.add_argument("--redraws", type=int, default=300)
    ap.add_argument("--truth", type=int, default=50)
    ap.add_argument("--work", default=str(w.WORK))
    ap.add_argument("--out", default=str(w.OUT))
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--layout-cache", default=None)
    a = ap.parse_args(argv)
    if os.environ.get("STUDY1_MAIN_RUN") != "1":
        sys.exit("set STUDY1_MAIN_RUN=1 (the main-cohort layout is read)")
    nw, _ = w.par.workers()
    if a.workers:
        nw = min(nw, a.workers)
    out, work = Path(a.out), Path(a.work)
    work.mkdir(parents=True, exist_ok=True); out.mkdir(parents=True, exist_ok=True)
    val = out / "followup_W1_validation.csv"
    if a.mode == "validate":
        rows = reproduce_s()
        write_csv(val, rows)
        bad = [r for r in rows if not r["ok"]]
        print(f"reproduction of follow-up S: {len(rows) - len(bad)}/{len(rows)} ok"); [print("  failing", r) for r in bad]
        sys.exit(2 if bad else 0)
    if not val.exists() or any(r["ok"] != "True" for r in csv.DictReader(open(val)) if r["check"] == "reproduce_S"):
        sys.exit("followup_W1_validation.csv is missing or shows a failed reproduction: W1 is not run (16b)")
    inp = w.w0_inputs()
    L = w.stretch_layout()
    if a.mode == "run":
        tasks = [(s, k, str(work)) for s in a.settings for k in range(a.datasets) if not w.path_ds(work, s, k).exists()]
        print(f"datasets to run: {len(tasks)} (workers {nw})", flush=True)
        w.pool_run(w.task, tasks, nw, w._init, (L, inp, a.shuffles, a.redraws), work, len(a.settings) * a.datasets, "W1 datasets")
    elif a.mode == "truth":
        L10 = w.replicate(L, 10)
        tasks = [(s, j, str(work)) for s in a.settings for j in range(a.truth) if not (work / f"truth_s{s:02d}_{j:03d}.npz").exists()]
        print(f"truth datasets to run: {len(tasks)} (workers {nw})", flush=True)
        w.pool_run(w.truth_task, tasks, nw, w._init_truth, (L10, inp), work, len(a.settings) * a.truth, "W1 truth")
    elif a.mode == "summarize":
        D = load(work, a.settings, a.datasets)
        fl = flatness(D, a.shuffles)
        vrows = [r for r in csv.DictReader(open(val)) if r["check"] == "reproduce_S"] + fl
        write_csv(val, vrows)
        if not all(r["ok"] in (True, "True") for r in fl):
            sys.exit("validation 2 (flatness at s0 and s3) failed: nothing else of W1 is read (16b)")
        T = truth(work, a.settings, a.truth)
        per, rows = summarize(D, T, a.shuffles)
        write_csv(out / "followup_W1_per_dataset.csv", [dict(setting=s, dataset=i // len(METHODS), **x) for s, lst in per.items() for i, x in enumerate(lst)])
        write_csv(out / "followup_W1_summary.csv", rows)
        write_csv(out / "followup_W1_truth.csv", [dict(setting=s, **{k: v for k, v in t.items() if k != "slopes"}, **{f"slope_p{j + 1}": float(t["slopes"][j]) for j in range(w.NPOS)}) for s, t in T.items()])
        ch = choose(rows)
        write_csv(out / "followup_W1_choice.csv", ch)
        write_csv(out / "followup_W1_counts.csv", [dict(setting=s, datasets=len(D[s]), point_fits_at_bound=int(sum(d["bound_point"] for d in D[s])),
                                                         shuffle_fits_at_bound=int(sum(d["bound_shuffle"] for d in D[s])),
                                                         **{f"{sc}_fits_at_bound": int(sum(d.get("bound_" + sc, 0) for d in D[s])) for sc in ("M0", "M1", "M2")},
                                                         seconds=float(sum(d["seconds"] for d in D[s]))) for s in D])
        print("chosen:", [c["chosen"] for c in ch if c["method"] == "decision"][0])
if __name__ == "__main__":
    main()
