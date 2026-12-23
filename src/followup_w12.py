"""Follow-up W12 (research plan 16d): the level of the shuffle test of the gap C under a flat slope, and where the shuffled-order line sits, read from
the stored W1 and W2 draws (no new fit). Runs where the W1 and W2 per-dataset files are (invented data only).
Quantities: (1) per W1 setting s0, s3, s6, s7 and for the W2 16-feature mean at d = 0: the share of datasets with shuffle p at most 0.05 (Wilson 95%);
(2) per setting and position: mean shuffled-order slope minus the flat truth (the W1 truth slopes of the setting; W2: its truth table at d = 0);
(3) the procedures-and-nulls table. Rules 1 to 4 of 16d.
Usage: STUDY1_MAIN_RUN=1 python src/followup_w12.py"""
from __future__ import annotations
import csv, math, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
OUT = ROOT / "outputs/tables/followups"
W1W, W2W = ROOT / "data/derived/followup_w1", ROOT / "data/derived/followup_w2"
FLAT = {0: "no dependence, flat means", 3: "serial dependence", 6: "changing means", 7: "dependence and changing means"}
NPOS, LEVEL, LIMIT = 6, 0.05, 0.08


def fvl(b):
    b = np.asarray(b, float)
    return b[..., 0], b[..., 1:].mean(-1), b[..., 1:].mean(-1) - b[..., 0]


def pval(C, Cs, n):
    return (1 + int((Cs[np.isfinite(Cs)] >= C).sum())) / (1 + n) if np.isfinite(C) else np.nan


def wilson(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n); h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - h) / d, (c + h) / d)


def w1_rows():
    truth = {int(r["setting"]): np.array([float(r[f"slope_p{p}"]) for p in range(1, NPOS + 1)]) for r in csv.DictReader(open(OUT / "followup_W1_truth.csv"))}
    lev, line = [], []
    for s, what in FLAT.items():
        files = sorted(W1W.glob(f"ds_s{s:02d}_*.npz"))
        ps, sh_means = [], []
        for f in files:
            d = np.load(f)
            _, _, C = fvl(d["point"]); _, _, Cs = fvl(d["shuffle"])
            ps.append(pval(float(C), Cs, d["shuffle"].shape[0])); sh_means.append(np.nanmean(d["shuffle"], 0))
        ps = np.array(ps); k, n = int((ps <= LEVEL).sum()), int(np.isfinite(ps).sum())
        lo, hi = wilson(k, n)
        lev.append(dict(source="W1", setting=s, what=what, quantity="one feature", datasets=n, rejected=k, rate=k / n, rate_lo=lo, rate_hi=hi,
                        within_limit=bool(k / n <= LIMIT)))
        m = np.mean(sh_means, 0) - truth[s]
        for p in range(NPOS):
            line.append(dict(source="W1", setting=s, what=what, position=p + 1, shuffled_minus_truth=float(m[p]), within_0_02=bool(abs(m[p]) <= 0.02)))
    return lev, line


def w2_rows():
    tr = {int(r["setting"]): r for r in csv.DictReader(open(OUT / "followup_W2_truth.csv"))}
    ps, sh_means = [], []
    for k in range(100):
        pt = np.load(W2W / f"c_s0_{k:03d}_k0_000.npz")["point"].mean(0)
        sh = np.concatenate([np.load(f)["beta"] for f in sorted(W2W.glob(f"c_s0_{k:03d}_k1_*.npz"))]).mean(1)
        _, _, C = fvl(pt); _, _, Cs = fvl(sh)
        ps.append(pval(float(C), Cs, sh.shape[0])); sh_means.append(np.nanmean(sh, 0))
    ps = np.array(ps); kk, n = int((ps <= LEVEL).sum()), int(np.isfinite(ps).sum())
    lo, hi = wilson(kk, n)
    lev = [dict(source="W2", setting=0, what="16 features, measured components, correlations, dependence and changing means", quantity="16-feature mean",
                datasets=n, rejected=kk, rate=kk / n, rate_lo=lo, rate_hi=hi, within_limit=bool(kk / n <= LIMIT))]
    flat = float(tr[0]["later"])   # truth at d = 0: the later level, positions flat up to Monte Carlo error (first 0.6933, later 0.6954)
    m = np.mean(sh_means, 0) - flat
    line = [dict(source="W2", setting=0, what="16-feature mean", position=p + 1, shuffled_minus_truth=float(m[p]), within_0_02=bool(abs(m[p]) <= 0.02))
            for p in range(NPOS)]
    return lev, line


PROCS = [dict(procedure="shuffle of stretch order within a side", null_tested="the stretches of a side are exchangeable in order (call means kept)",
              not_tested="that a side has no serial dependence; the clock-bin rise", check="W12 (this table): level under a flat slope in five settings"),
         dict(procedure="re-draw of people (M2p)", null_tested="none; gives the sampling interval of the series", not_tested="validity when the real structure "
              "differs from the generator's", check="W1 and W2 coverage (16b, 16c)"),
         dict(procedure="topic control (10 components as covariates)", null_tested="none; removes the part of the series that the topic directions explain",
              not_tested="topic not captured by the 10 directions", check="not checked")]


def write(path, rows):
    cols = list(dict.fromkeys(c for r in rows for c in r))
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols); w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 6) if isinstance(v, float) else v) for k, v in r.items()})


def main():
    l1, n1 = w1_rows(); l2, n2 = w2_rows()
    lev, line = l1 + l2, n1 + n2
    rule1 = any(r["source"] == "W1" and r["setting"] in (3, 6, 7) and not r["within_limit"] for r in lev)
    rule3 = all(r["within_0_02"] for r in line if r["source"] == "W1")
    dec = [dict(rule="16d rule 1 or 2", result="shuffle p dropped for stretch order" if rule1 else "shuffle p kept; level checked in these settings"),
           dict(rule="16d rule 3", result="shuffled line drawn from the shuffles" if rule3 else "figures draw the mean of the later positions as reference"),
           dict(rule="16d rule 4", result="clock bins not checked here")]
    write(OUT / "followup_W12_level.csv", lev); write(OUT / "followup_W12_shuffled_line.csv", line)
    write(OUT / "followup_W12_procedures.csv", PROCS); write(OUT / "followup_W12_decision.csv", dec)
    for r in lev:
        print(f"{r['source']} s{r['setting']} {r['what']}: {r['rejected']}/{r['datasets']} = {r['rate']:.3f} [{r['rate_lo']:.3f}, {r['rate_hi']:.3f}]")
    print("worst shuffled-line gap", max(abs(r["shuffled_minus_truth"]) for r in line)); [print(d) for d in dec]


if __name__ == "__main__":
    main()
