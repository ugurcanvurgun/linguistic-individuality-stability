"""Follow-up W2, part 2: validations 1 to 3 of 16c, summaries and rules J1 to J6, command line (python src/followup_w2.py ...).
Validation 3 is run on the first 20 replicates of every kind of W1 dataset 0 of setting 0 (point fits, shuffles, M1, M2) and requires equality to 1e-6."""
from __future__ import annotations
import argparse, csv, math, os, sys, time
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import followup_w1 as w1, followup_w1_rules as r1, followup_w2 as w2  # noqa: E402
import followup_g as g  # noqa: E402
FAMS = {fam: [i for i, f in enumerate(g.FEATURES) if g.FAM_OF[f] == fam] for fam in g.FAMILIES}
def validate3(L, n=20):
    """W2 code with one feature, identity correlations and the W1 inputs (setting 0: no AR, flat means) against the stored W1 dataset 0 of setting 0."""
    inp = w1.w0_inputs()
    ref = np.load(w1.path_ds(w1.WORK, 0, 0))
    comp, phi, tau, m, I1 = [inp["comp"]], np.array([0.0]), np.array([inp["tau"]]), np.zeros((1, w2.NPOS)), np.eye(1)
    rng = lambda role: w1.rng_for(0, 0, role)
    present = np.ones((1, L["person"].size), bool)
    V = w2.generate(rng(0), L, comp, phi, tau, 0.0, m, I1, I1)
    J = w2.Joint(L, V, present)
    rows = [dict(check="v3_point", n=6, max_abs_diff=float(np.nanmax(np.abs(J.point[0] - ref["point"]))))]
    sh = np.array([J.shuffled(rng(1 + k))[0][0] for k in range(n)])
    rows.append(dict(check="v3_shuffle", n=n, max_abs_diff=float(np.nanmax(np.abs(sh - ref["shuffle"][:n])))))
    m1 = np.array([J.redrawn(rng(501 + k), "M1")[0][0] for k in range(n)])
    rows.append(dict(check="v3_M1", n=n, max_abs_diff=float(np.nanmax(np.abs(m1 - ref["M1"][:n])))))
    cm, mm, a = w2.m2_params(L, V, present, J.point, None)
    m2 = []
    for k in range(n):
        V2 = w2.generate(rng(801 + k), L, cm, phi, tau, 0.0, mm, I1, I1, a_pos=a)
        m2.append(w2.Joint(L, V2, present).point[0])
    rows.append(dict(check="v3_M2", n=n, max_abs_diff=float(np.nanmax(np.abs(np.array(m2) - ref["M2"][:n])))))
    for r in rows:
        r["ok"] = bool(r["max_abs_diff"] <= 1e-6)
    return rows
def load(work, s, k, n_sh, n_rd):
    p = lambda kind, b0: np.load(w2.chunk_path(work, s, k, kind, b0))
    pt = p(0, 0)
    d = dict(point=pt["point"], corr=pt["corr"], bound_point=int(pt["bound"]))
    for kind, name, n in ((1, "shuffle", n_sh), (2, "M1", n_rd), (3, "M2", n_rd)):
        parts = [p(kind, b0) for b0 in range(0, n, w2.BLOCK)]
        d[name] = np.concatenate([x["beta"] for x in parts]); d["bound_" + name] = int(sum(int(x["bound"]) for x in parts))
        d["failed_" + name] = int(sum(int(x["failed"]) for x in parts))
    return d
def mean_over(arr, idx):
    """Mean over the features idx (axis -2), missing if any feature is missing (17w)."""
    return arr[..., idx, :].mean(axis=-2)
def as_series(d, idx):
    out = dict(point=mean_over(d["point"], idx), shuffle=mean_over(d["shuffle"], idx))
    for sc in ("M1", "M2"):
        out[sc] = mean_over(d[sc], idx); out["bound_" + sc] = d["bound_" + sc]; out["failed_" + sc] = d["failed_" + sc]
    return out
def truth(work, n_truth):
    T = {}
    for s in w2.SETTINGS:
        pts = np.array([np.load(Path(work) / f"truth_s{s}_{j:03d}.npz")["point"] for j in range(n_truth)])     # n x 16 x 6
        T[s] = pts.mean(axis=0)
    return T
def series_truth(Tm, idx):
    sl = Tm[idx].mean(axis=0); f, lat, C = r1.fvl(sl)
    return dict(first=float(f), later=float(lat), C=float(C), ratio=float(f / lat))
def summarize(D, T, n_sh, rows_of):
    out = []
    for label, idx in rows_of:
        for s in w2.SETTINGS:
            per = [x for d in D[s] for x in r1.per_dataset(as_series(d, idx), n_sh)]
            t = series_truth(T[s], idx)
            for mm in ("M1p", "M1b", "M2p", "M2b"):
                m = [x for x in per if x["method"] == mm]; n = len(m)
                row = dict(row=label, setting=s, d=w2.SETTINGS[s], method=mm, datasets=n)
                for q in ("first", "later", "C", "ratio"):
                    v = np.array([x[q] for x in m]); row[f"bias_{q}"] = float(np.nanmean(v) - t[q]); row[f"bias_{q}_se"] = float(np.nanstd(v, ddof=1) / math.sqrt(n))
                for q in ("C", "ratio"):
                    lo = np.array([x[f"{q}_lo"] for x in m]); hi = np.array([x[f"{q}_hi"] for x in m]); fin = np.isfinite(lo) & np.isfinite(hi)
                    k = int(((lo <= t[q]) & (t[q] <= hi))[fin].sum()); nn = int(fin.sum())
                    row[f"cover_{q}"] = k / nn if nn else np.nan; row[f"cover_{q}_lo"], row[f"cover_{q}_hi"] = r1.wilson(k, nn)
                    row[f"width_{q}_median"] = float(np.median((hi - lo)[fin])) if nn else np.nan
                for q in ["C", "later", "ratio"] + [f"p{j + 1}" for j in range(w2.NPOS)]:
                    row[f"shift_{q}"] = float(np.nanmean([x[f"shift_{q}"] for x in m]))
                kb = sum(x["buildup"] for x in m); row["buildup_share"] = kb / n; row["buildup_lo"], row["buildup_hi"] = r1.wilson(kb, n)
                kr = sum(x["rule_090"] for x in m); row["rule090_share"] = kr / n
                row["ratio_undefined_share"] = sum(not x["ratio_defined"] for x in m) / n
                row["redraws_dropped_share"] = float(sum(x["redraws_dropped"] for x in m) / sum(x["redraws"] for x in m))
                row["truth_C"], row["truth_ratio"] = t["C"], t["ratio"]
                out.append(row)
    return out
def choose(rows):
    H = [r for r in rows if r["row"] == "mean_over_features"]
    out = []
    for mm in ("M1p", "M1b", "M2p", "M2b"):
        R = {r["setting"]: r for r in H if r["method"] == mm}
        why = []
        if not all(abs(R[s][f"bias_{q}"]) <= (0.025 if q == "ratio" else 0.02) for s in R for q in ("first", "later", "C", "ratio")):
            why.append("J1")
        if any(abs(R[s][f"shift_{q}"]) > 0.02 for s in R for q in ["C", "later"] + [f"p{j + 1}" for j in range(w2.NPOS)]) or \
                any(np.isfinite(R[s]["shift_ratio"]) and abs(R[s]["shift_ratio"]) > 0.025 for s in R):
            why.append("J2")
        if any(not (R[s][f"cover_{q}"] >= 0.90) for s in R for q in ("C", "ratio")):
            why.append("J3")
        if R[0]["buildup_share"] > 0.10 or R[1]["rule090_share"] > 0.075:
            why.append("J4")
        out.append(dict(method=mm, out_by=" ".join(why) or "none", mean_width_C=float(np.mean([R[s]["width_C_median"] for s in R])),
                        power_010=R[1]["buildup_share"], max_redraws_dropped_share=max(R[s]["redraws_dropped_share"] for s in R)))
    alive = [o for o in out if o["out_by"] == "none"]
    choice = min(alive, key=lambda o: o["mean_width_C"])["method"] if alive else "calibration fails (branch 2 of PLAN (a))"
    for o in out:
        o["chosen"] = o["method"] == choice
        o["J6_wording"] = "could not detect" if o["power_010"] < 0.5 else ("could not reliably detect" if o["power_010"] < 0.8 else "detects")
    out.append(dict(method="decision", out_by="", mean_width_C="", power_010="", max_redraws_dropped_share="", chosen=choice, J6_wording=""))
    return out
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["validate", "run", "truth", "summarize"])
    ap.add_argument("--datasets", type=int, default=100)
    ap.add_argument("--shuffles", type=int, default=200)
    ap.add_argument("--redraws", type=int, default=300)
    ap.add_argument("--truth", type=int, default=20)
    ap.add_argument("--settings", type=int, nargs="*", default=list(w2.SETTINGS))
    ap.add_argument("--work", default=str(w2.WORK))
    ap.add_argument("--out", default=str(w2.OUT))
    ap.add_argument("--workers", type=int, default=None)
    a = ap.parse_args(argv)
    if os.environ.get("STUDY1_MAIN_RUN") != "1":
        sys.exit("set STUDY1_MAIN_RUN=1")
    nw, _ = w1.par.workers()
    if a.workers:
        nw = min(nw, a.workers)
    out, work = Path(a.out), Path(a.work); out.mkdir(parents=True, exist_ok=True); work.mkdir(parents=True, exist_ok=True)
    val = out / "followup_W2_validation.csv"
    L, present, real = w2.layout()
    if a.mode == "validate":
        rows = validate3(L)
        r1.write_csv(val, rows); bad = [r for r in rows if not r["ok"]]
        print(f"validation 3: {len(rows) - len(bad)}/{len(rows)} ok", rows); sys.exit(2 if bad else 0)
    if not val.exists() or any(r["ok"] != "True" for r in csv.DictReader(open(val)) if r["check"].startswith("v3")):
        sys.exit("followup_W2_validation.csv is missing or shows a failed validation 3: W2 is not run")
    inp = w2.inputs()
    if a.mode == "run":
        tasks = []
        for s in a.settings:
            for k in range(a.datasets):
                tasks.append((s, k, 0, 0, 1, str(work)))
                for kind, n in ((1, a.shuffles), (2, a.redraws), (3, a.redraws)):
                    tasks += [(s, k, kind, b0, min(w2.BLOCK, n - b0), str(work)) for b0 in range(0, n, w2.BLOCK)]
        tasks = [t for t in tasks if not w2.chunk_path(work, t[0], t[1], t[2], t[3]).exists()]
        tasks.sort(key=lambda t: (-t[2], t[0], t[1], t[3]))     # M2 chunks (the slowest) first
        print(f"chunks to run: {len(tasks)} (workers {nw})", flush=True)
        w1.pool_run(w2.task, tasks, nw, w2._init, (L, present, inp), work, len(tasks), "W2 chunks")
    elif a.mode == "truth":
        L10 = w1.replicate(L, 10); present10 = np.tile(present, (1, 10))
        tasks = [(s, j, str(work)) for s in a.settings for j in range(a.truth) if not (work / f"truth_s{s}_{j:03d}.npz").exists()]
        w1.pool_run(w2.truth_task, tasks, nw, w2._init_truth, (L10, present10, inp), work, len(tasks), "W2 truth")
    else:
        D = {s: [load(work, s, k, a.shuffles, a.redraws) for k in range(a.datasets)] for s in a.settings}
        Rreal = w2.pair_corr(np.where(present, real, 0.0), present)
        Rsim = np.mean([d["corr"] for s in D for d in D[s]], axis=0)
        v1 = float(np.abs(Rsim - Rreal)[np.triu_indices(16, 1)].mean())
        allf = list(range(16))
        pts = np.array([mean_over(d["point"], allf) for d in D[0]]); mm_, se = pts.mean(0), pts.std(0, ddof=1) / math.sqrt(len(pts))
        v2 = bool(np.all(np.abs(mm_ - mm_.mean()) <= 3 * np.sqrt(se ** 2 + (se ** 2).mean() / len(mm_))))
        vrows = [r for r in csv.DictReader(open(val)) if r["check"].startswith("v3")]
        vrows += [dict(check="v1_correlation_mean_abs_diff", n=120, max_abs_diff=v1, ok=bool(v1 <= 0.05)),
                  dict(check="v2_flat_16_feature_mean_d0", n=len(pts), max_abs_diff=float(np.max(np.abs(mm_ - mm_.mean()))), ok=v2)]
        r1.write_csv(val, vrows)
        if not (v1 <= 0.05 and v2):
            sys.exit("validation 1 or 2 of W2 failed: nothing else is read (16c)")
        T = truth(work, a.truth)
        rows_of = [("mean_over_features", allf)] + [(f"family:{fam}", idx) for fam, idx in FAMS.items() if idx] + [(f"feature:{f}", [i]) for i, f in enumerate(g.FEATURES)]
        rows = summarize(D, T, a.shuffles, rows_of)
        r1.write_csv(out / "followup_W2_summary.csv", rows)
        ch = choose(rows); r1.write_csv(out / "followup_W2_choice.csv", ch)
        r1.write_csv(out / "followup_W2_truth.csv", [dict(setting=s, **{k: v for k, v in series_truth(T[s], allf).items()}) for s in T])
        r1.write_csv(out / "followup_W2_counts.csv", [dict(setting=s, datasets=len(D[s]), point_fits_at_bound=sum(d["bound_point"] for d in D[s]),
                                                           **{f"{k}_fits_at_bound": sum(d["bound_" + k] for d in D[s]) for k in ("shuffle", "M1", "M2")}) for s in D])
        print("chosen:", [c["chosen"] for c in ch if c["method"] == "decision"][0])
if __name__ == "__main__":
    main()
