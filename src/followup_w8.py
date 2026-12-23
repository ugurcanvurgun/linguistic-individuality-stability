"""Follow-up W8 (research plan 16h, run as 17ah): the median feature reliability and the profile reliability recomputed in every joint re-draw of the
J components, and the paired comparison of one 30-minute call with three 10-minute calls. No refit; Mac only.
Usage: STUDY1_MAIN_RUN=1 python src/followup_w8.py"""
from __future__ import annotations
import csv, os, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import followup_j as fj  # noqa: E402
import followup_jn_common as C  # noqa: E402
import followup_g as g  # noqa: E402
OUT = g.OUT
CK = ROOT / "data/derived/followups_jn/J"
CELLS = [(k, mi) for k in (1, 2, 3) for mi in (3, 10, 15, 30)]
PAIRS = [("3x10_minus_1x30", (3, 10), (1, 30)), ("3x10_minus_2x15", (3, 10), (2, 15)), ("1x30_minus_2x15", (1, 30), (2, 15))]


def main():
    if os.environ.get("STUDY1_MAIN_RUN") != "1":
        sys.exit("set STUDY1_MAIN_RUN=1")
    ck = C.Ckpt(CK)
    comps = []
    for fi in range(16):
        comp, info = fj.load_comps(ck, "candor", "all", 250, fi, 1000)
        comps.append(comp)
    comps = np.stack(comps)                                                  # (16, 1001, 4)
    rows_ref = [r for r in csv.DictReader(open(OUT / "followup_J_mdc_by_minutes.csv")) if r["corpus"] == "0" and r["subset"] == "0"]
    r0 = rows_ref[0]; m = C.WORDS * float(r0["n"]) / float(r0["minutes_target"])
    ncell = [(k, mi * m / C.WORDS) for k, mi in CELLS]
    Rf = np.stack([np.stack([fj.feature_quantities(comps[f], k, n)["reliability"] for k, n in ncell], -1) for f in range(16)])   # (16, 1001, cells)
    Rmed = np.median(Rf, axis=0)                                                                                               # (1001, cells)
    RP = fj.profile_quantities(comps, ncell)["reliability"]                                                                    # (1001, cells)
    ref = {(r["feature"], int(r["k"]), int(float(r["minutes_target"]))): float(r["reliability"]) for r in rows_ref}
    val = []
    for ci, (k, mi) in enumerate(CELLS):
        if mi == 15:
            continue
        for f in range(16):
            d = float(Rf[f, 0, ci] - ref[(str(f), k, mi)])
            val.append(dict(check="feature_point", feature=f, k=k, minutes=mi, diff=d, ok=bool(abs(d) <= 1e-6)))
        d = float(RP[0, ci] - ref[("99", k, mi)])
        val.append(dict(check="profile_point", feature=99, k=k, minutes=mi, diff=d, ok=bool(abs(d) <= 1e-6)))
    g.write_csv(OUT / "followup_W8_validation.csv", val)
    bad = [v for v in val if not v["ok"]]
    print(f"validation {len(val) - len(bad)}/{len(val)} ok")
    if bad:
        sys.exit("W8 validation failed (17ah)")
    rows = []
    for ci, (k, mi) in enumerate(CELLS):
        med_lim_lo = float(np.median([float(ref[(str(f), k, mi)]) for f in range(16)])) if mi != 15 else np.nan
        lo_l = [float(r["reliability_lo"]) for r in rows_ref if r["feature"] != "99" and int(r["k"]) == k and int(float(r["minutes_target"])) == mi]
        hi_l = [float(r["reliability_hi"]) for r in rows_ref if r["feature"] != "99" and int(r["k"]) == k and int(float(r["minutes_target"])) == mi]
        lo, hi = C.pct_interval(Rmed[1:, ci]); plo, phi = C.pct_interval(RP[1:, ci])
        rows.append(dict(k=k, minutes_per_call=mi, total_minutes=k * mi, median_feature_reliability=float(Rmed[0, ci]), median_lo=lo, median_hi=hi,
                         D4_median_of_limits_lo=float(np.median(lo_l)) if lo_l else np.nan, D4_median_of_limits_hi=float(np.median(hi_l)) if hi_l else np.nan,
                         profile_reliability=float(RP[0, ci]), profile_lo=plo, profile_hi=phi))
    idx = {c: i for i, c in enumerate(CELLS)}
    pr = []
    for name, a, b in PAIRS:
        for q, A in (("median_feature", Rmed), ("profile", RP)):
            D = A[:, idx[a]] - A[:, idx[b]]
            lo, hi = C.pct_interval(D[1:])
            pr.append(dict(comparison=name, quantity=q, difference=float(D[0]), lo=lo, hi=hi, share_draws_above_0=float(np.mean(D[1:][np.isfinite(D[1:])] > 0)),
                           headline=name == "3x10_minus_1x30"))
    g.write_csv(OUT / "followup_W8_reliability.csv", rows)
    g.write_csv(OUT / "followup_W8_paired.csv", pr)
    g.write_csv(OUT / "followup_W8_conversion.csv", [dict(median_own_words_per_minute=m, note="fixed conversion, no interval (16h rule 3)")])
    for r in rows:
        print(r["k"], r["minutes_per_call"], f"median {r['median_feature_reliability']:.3f} [{r['median_lo']:.3f}, {r['median_hi']:.3f}] D4 limits [{r['D4_median_of_limits_lo']:.3f}, {r['D4_median_of_limits_hi']:.3f}]  profile {r['profile_reliability']:.3f} [{r['profile_lo']:.3f}, {r['profile_hi']:.3f}]")
    for r in pr:
        print(r)


if __name__ == "__main__":
    main()
