"""Follow-up v11 rise and fall p (paper version 11; feeds the "fall p" of Table 3 and Table D3; follow-up, added after the main
results; the main results are unchanged). Writes followup_v11_rise_fall_p.csv: for the series G0 and G4 and the 16 features, the real rise of the first
stretch and its one-sided shuffle p in both directions. No fits are run: the shuffle draws are the 1,000 stored ones that W4 reused (followup_g chunk
files, kind 1, 'rise' array [shuffles, features], in WORK of followup_g), and the real rise is the 'rise' column of followup_W4_ratio_contrast.csv
(row_type feature).
Method  p_rise = (1 + #{shuffled rise >= real rise}) / (M + 1); p_fall = (1 + #{shuffled rise <= real rise}) / (M + 1); M = 1000 (non-finite shuffled
        values are not counted, M stays 1000, as in followup_g.p_up). The check: p_rise must equal rise_p_shuffle (8 decimals) of the same row
        of followup_W4_ratio_contrast.csv (exit code 1 and nothing written if not).
Usage   STUDY1_MAIN_RUN=1 OMP_NUM_THREADS=1 python src/followup_v11_rise_fall_p.py [--out FILE]   (after followup_g.py run and followup_w4.py summarize)
"""
from __future__ import annotations
import argparse, csv, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import followup_g as g  # noqa: E402
M = 1000
VERSIONS = (0, 4)
OUT = g.OUT / "followup_v11_rise_fall_p.csv"
W4 = g.OUT / "followup_W4_ratio_contrast.csv"
COLUMNS = ["series", "feature", "rise", "p_rise", "p_fall", "shuffles"]
def p_both(shuffled, real):
    sh = np.asarray(shuffled, float)
    sh = sh[np.isfinite(sh)]
    return (1 + int((sh >= real).sum())) / (M + 1), (1 + int((sh <= real).sum())) / (M + 1)
def stored_shuffle_rises(v, work=g.WORK):
    """[M, 16] shuffle rises of version v from the followup_g chunk files (kind 1). The chunk name carries a hash of the spec, which includes the
    absolute path of the stretch table, so the stored chunks are found by version prefix; exactly one stored spec per version is required."""
    ids = sorted({p.name.split("_k1_")[0] for p in Path(work).glob(f"G_v{v}_*_k1_*.npz")})
    if len(ids) != 1:
        sys.exit(f"expected one stored shuffle set for version {v} in {work}, found {ids}")
    files = sorted(Path(work).glob(f"{ids[0]}_k1_*.npz"), key=lambda p: int(p.stem.rsplit("_", 1)[1]))
    rise = np.concatenate([np.load(f)["rise"] for f in files])
    if rise.shape[0] < M or rise.shape[1] != len(g.FEATURES):
        sys.exit(f"stored shuffles of version {v} have shape {rise.shape}")
    return rise[:M]
def build():
    w4 = {(r["series"], r["name"]): r for r in csv.DictReader(open(W4)) if r["row_type"] == "feature"}
    rows = []
    for v in VERSIONS:
        rise_sh = stored_shuffle_rises(v)
        for i, f in enumerate(g.FEATURES):
            r = w4[(f"G{v}", f)]
            real = float(r["rise"])
            pr, pf = p_both(rise_sh[:, i], real)
            if round(pr, 8) != float(r["rise_p_shuffle"]):             # W4 rounds to 8 decimals
                sys.exit(f"p_rise of G{v} {f} ({pr}) differs from rise_p_shuffle of W4 ({r['rise_p_shuffle']})")
            rows.append(dict(series=f"G{v}", feature=f, rise=real, p_rise=pr, p_fall=pf, shuffles=M))
    return rows
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()
    rows = build()
    with open(a.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {a.out} ({len(rows)} rows)")
if __name__ == "__main__":
    main()
