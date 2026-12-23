"""Follow-up R (research plan 15c; plan analysis E of the Review 1 revision; added after the main run, after review).
Feature-, family- and reliability-weighted summaries of the first-stretch contrast C and ratio of follow-up G, and the heterogeneity of C across features.
R adds no model fit and no random number: it summarizes the stored re-draws and shuffles of follow-up G (cache data/derived/followup_g, versions 0 and 4).
Before anything is written, the stored values are checked: the point curves must equal followup_G_series.csv and every row of followup_G_ratio_contrast.csv must be
reproduced from the stored replicates to 1e-6 (this also serves as the hash check of the plan: chunk files are keyed by a hash of the version's specification and read
only if contiguous from replicate 0). If a check fails, followup_R_validation.csv says so, no table is written and the version must be rerun with the G seeds.
Definitions (plan 15c, details fixed here)
  C_f, ratio_f   contrast mean(beta_1..beta_10) - beta_0 and ratio beta_0 / mean(beta_1..beta_10) of feature f, per re-draw (12f).
  summary        sum_f w_f C_f, with weights w: R1 1/16 each; R2 each of the six families 1/6, split equally among its features; R3 reliability of the feature for one
                 250-word stretch (followup_J_reliability_grid.csv, corpus 0, subset 0, k = 1 call, n = 1 window), clipped at 0 and normalized; R4 1/(16 - n) on the
                 features outside one family (six values). The ratio of a summary is its weighted first level over its weighted later level, per re-draw.
  tau-squared    variance of C_f across features (ddof 1) minus the mean over features of s_f^2 (s_f^2 = variance of C_f over re-draws, ddof 1), floored at 0; its interval
                 and I-squared interval come from the same quantity on each re-draw (s_f^2 fixed). I-squared = tau-squared / observed variance.
  Q              sum_f (C_f - Cbar_w)^2 / s_f^2, Cbar_w = inverse-variance weighted mean. Reference: re-draw values of each feature centered at the feature's re-draw mean and
                 shifted to Cbar_w, Q computed on each re-draw with the same fixed s_f^2; p = (1 + #{Q* >= Q}) / (1 + valid re-draws).
Usage   STUDY1_MAIN_RUN=1 .venv/bin/python src/followup_r.py
"""
from __future__ import annotations
import csv
import os
import sys
import time
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import followup_g as g  # noqa: E402
OUT = g.OUT
GRID = OUT / "followup_J_reliability_grid.csv"
VERSIONS = (0, 4)
VERSION_LABEL = {0: "main", 4: "topic_directions"}
TOL = 1e-6
# fixed text labels of the output tables (study_exps.check_numbers_only counts any other non-numeric cell as a violation)
LABELS = ({"R1_feature_weighted", "R2_family_weighted", "R3_reliability_weighted", "R4_leave_one_family_out", "features_16", "families_6", "topic_directions",
           "point_beta_vs_G_series", "stored_replicates_vs_G_ratio_contrast", "contrast_C", "C_lo", "C_hi", "C_p_shuffle", "ratio", "ratio_lo", "ratio_hi",
           "k=1 call, n=1 window (250 own words)", "k=1 call, n=4 windows (1,000 own words); no cell for one stretch"} | {f"bin_{b}" for b in range(20)})
g.se.LABELS |= LABELS
# ------------------------------------------------------------------------------------------------ weights
def reliability_weights(features, grid=GRID):
    """R3 weights and the cell used. One 250-word stretch = corpus 0 (CANDOR), subset 0, k = 1 call, n = 1 window of 250 words; if the grid has no such cell, n = 4
    windows (1,000 own words) at k = 1. Returns (weights, reliabilities, cell description)."""
    rows = [r for r in csv.DictReader(open(grid)) if r["corpus"] == "0" and r["subset"] == "0" and r["k"] == "1"]
    for n, desc in ((1, "k=1 call, n=1 window (250 own words)"), (4, "k=1 call, n=4 windows (1,000 own words); no cell for one stretch")):
        cell = {int(r["feature"]): float(r["reliability"]) for r in rows if int(r["n"]) == n}
        if len(cell) == len(features):
            rel = np.array([cell[i] for i in range(len(features))])
            w = np.clip(rel, 0, None)
            return w / w.sum(), rel, desc
    raise RuntimeError("reliability grid has no usable cell")
def weight_sets(features, grid=GRID):
    """All weight vectors of R1 to R4: list of (summary, family dropped, weights)."""
    nf = len(features)
    fams = [g.FAM_OF[f] for f in features]
    fam_list = [fam for fam in g.FAMILIES if fam in fams]
    out = [("R1_feature_weighted", "", np.full(nf, 1.0 / nf))]
    w2 = np.array([1.0 / (len(fam_list) * fams.count(fam)) for fam in fams])
    out.append(("R2_family_weighted", "", w2))
    out.append(("R3_reliability_weighted", "", reliability_weights(features, grid)[0]))
    for fam in fam_list:
        keep = np.array([x != fam for x in fams])
        out.append(("R4_leave_one_family_out", fam, keep / keep.sum()))
    return out
# ------------------------------------------------------------------------------------------------ summaries
def weighted_levels(first, later, w):
    """Weighted first and later level over the last axis; nan unless every feature with weight > 0 is finite."""
    need = w > 0
    ok = np.isfinite(first[..., need]).all(axis=-1) & np.isfinite(later[..., need]).all(axis=-1)
    F = np.where(ok, (np.where(need, first, 0.0) * w).sum(axis=-1), np.nan)
    L = np.where(ok, (np.where(need, later, 0.0) * w).sum(axis=-1), np.nan)
    return F, L
def summary_rows(version, features, point, shuf, boot, n_shuffle, grid=GRID):
    """point [nf, B]; shuf, boot [R, nf, B] (G beta arrays). One row per summary of R1 to R4."""
    split = lambda a: (a[..., 0], a[..., 1:].mean(axis=-1))
    (pf, pl_), (sf, sl), (bf, bl) = split(point), split(shuf), split(boot)
    rows = []
    for name, fam, w in weight_sets(features, grid):
        Fp, Lp = weighted_levels(pf, pl_, w)
        Fs, Ls = weighted_levels(sf, sl, w)
        Fb, Lb = weighted_levels(bf, bl, w)
        Cp, Cs, Cb = Lp - Fp, Ls - Fs, Lb - Fb
        ratio_b = Fb / Lb
        clo, chi = g.pct(Cb)
        qlo, qhi = g.pct(ratio_b)
        rows.append(dict(version=version, summary=name, family_dropped=fam, n_features_weighted=int((w > 0).sum()), first_level=float(Fp), later_level=float(Lp),
                         contrast_C=float(Cp), C_lo=clo, C_hi=chi, C_lo_above_0=bool(clo > 0), C_hi_share_of_later=float(chi / Lp) if Lp > 0 else np.nan,
                         ratio=float(Fp / Lp), ratio_lo=qlo, ratio_hi=qhi, ratio_lo_at_least_0_90=bool(qlo >= 0.90), C_p_shuffle=g.p_up(Cs, Cp, n_shuffle),
                         n_boot_valid=int(np.isfinite(Cb).sum()), n_boot_total=int(Cb.size), share_boot_all_fits_finite=float(np.isfinite(Cb).mean()),
                         n_shuffle_valid=int(np.isfinite(Cs).sum())))
    return rows
# ------------------------------------------------------------------------------------------------ heterogeneity
def heterogeneity(C_point, C_boot):
    """C_point [k], C_boot [R, k] (re-draw values; rows with any non-finite value are dropped). Returns dict of R5 and R6 quantities."""
    ok = np.isfinite(C_boot).all(axis=1)
    Cb = C_boot[ok]
    k = C_point.size
    s2 = Cb.var(axis=0, ddof=1)
    mean_s2 = float(s2.mean())
    obs_var = float(C_point.var(ddof=1))
    tau2 = max(0.0, obs_var - mean_s2)
    var_r = Cb.var(axis=1, ddof=1)
    tau2_r = np.maximum(0.0, var_r - mean_s2)
    i2_r = np.where(var_r > 0, tau2_r / np.where(var_r > 0, var_r, 1.0), np.nan)
    wts = 1.0 / s2
    cbar = float((wts * C_point).sum() / wts.sum())
    Q = float((wts * (C_point - cbar) ** 2).sum())
    centered = Cb - Cb.mean(axis=0) + cbar
    cb_r = (centered * wts).sum(axis=1) / wts.sum()
    Qr = (wts * (centered - cb_r[:, None]) ** 2).sum(axis=1)
    p = (1 + int((Qr >= Q).sum())) / (1 + Qr.size)
    pos = (Cb > 0).sum(axis=1)
    return dict(k=k, n_redraws_valid=int(ok.sum()), observed_variance=obs_var, mean_sampling_variance=mean_s2, tau2=tau2, tau2_lo=g.pct(tau2_r)[0], tau2_hi=g.pct(tau2_r)[1],
                I2=float(tau2 / obs_var) if obs_var > 0 else np.nan, I2_lo=g.pct(i2_r)[0], I2_hi=g.pct(i2_r)[1], Q=Q, Q_df=k - 1, Q_p=float(p),
                inverse_variance_mean=cbar, n_C_above_0=int((C_point > 0).sum()), n_C_above_0_lo=g.pct(pos.astype(float))[0], n_C_above_0_hi=g.pct(pos.astype(float))[1])
def per_feature_C(point, boot):
    return point[:, 1:].mean(axis=1) - point[:, 0], boot[:, :, 1:].mean(axis=2) - boot[:, :, 0]
def family_C(features, Cf_point, Cf_boot):
    fams = [fam for fam in g.FAMILIES if any(g.FAM_OF[f] == fam for f in features)]
    idx = [[i for i, f in enumerate(features) if g.FAM_OF[f] == fam] for fam in fams]
    return fams, np.array([Cf_point[i].mean() for i in idx]), np.stack([Cf_boot[:, i].mean(axis=1) for i in idx], axis=1)
def heterogeneity_rows(version, features, point, boot):
    Cp, Cb = per_feature_C(point, boot)
    fams, Fp, Fb = family_C(features, Cp, Cb)
    rows = []
    for scope, cp, cb in (("features_16", Cp, Cb), ("families_6", Fp, Fb)):
        h = heterogeneity(cp, cb)
        rows.append(dict(version=version, scope=scope, **h))
    return rows
# ------------------------------------------------------------------------------------------------ validation against the stored G tables
def validation_rows(version, features, point, shuf, boot, n_shuffle):
    """The stored replicates must reproduce every row of followup_G_ratio_contrast.csv (this version) and every point value of followup_G_series.csv."""
    Gc = {(r["row_type"], r["name"]): r for r in csv.DictReader(open(OUT / "followup_G_ratio_contrast.csv")) if r["version"] == str(version) and float(r["first_minute_start"]) == 0.0}
    Gs = {(r["row_type"], r["name"], int(r["bin"])): float(r["coefficient"]) for r in csv.DictReader(open(OUT / "followup_G_series.csv"))
          if r["version"] == str(version) and r["curve"] == "self_match"}
    rows = []
    for rt, name, idx in g.row_defs(features):
        for b in range(point.shape[1]):
            d = float(point[idx].mean(axis=0)[b] - Gs[(rt, name, b)])
            rows.append(dict(version=version, check="point_beta_vs_G_series", row_type=rt, name=name, item=f"bin_{b}", diff=d, ok=bool(abs(d) <= TOL)))
        P_b, S_b, B_b = point[idx].mean(axis=0), shuf[:, idx, :].mean(axis=1), boot[:, idx, :].mean(axis=1)
        lat = lambda x: x[..., 1:].mean(axis=-1)
        C_p, C_s, C_b = lat(P_b) - P_b[0], lat(S_b) - S_b[:, 0], lat(B_b) - B_b[:, 0]
        mine = dict(contrast_C=float(C_p), C_lo=g.pct(C_b)[0], C_hi=g.pct(C_b)[1], C_p_shuffle=g.p_up(C_s, C_p, n_shuffle))
        if Gc[(rt, name)]["ratio_defined"] == "True":
            ratio_b = B_b[:, 0] / lat(B_b)
            mine.update(ratio=float(P_b[0] / lat(P_b)), ratio_lo=g.pct(ratio_b)[0], ratio_hi=g.pct(ratio_b)[1])
        for k, v in mine.items():
            d = float(v) - float(Gc[(rt, name)][k])
            rows.append(dict(version=version, check="stored_replicates_vs_G_ratio_contrast", row_type=rt, name=name, item=k, diff=d, ok=bool(abs(d) <= TOL)))
    return rows
# ------------------------------------------------------------------------------------------------ driver
def main(argv=None):
    if os.environ.get("STUDY1_MAIN_RUN") != "1":
        sys.exit("set STUDY1_MAIN_RUN=1 (the main-cohort tables are read)")
    log = lambda s: print(time.strftime("%H:%M:%S"), s, flush=True)
    t0 = time.time()
    summ, het, val, cnt = [], [], [], []
    inputs = {}
    for v in VERSIONS:
        spec = g.make_spec(v, g.FEATURES, g.MAIN_TABLE)
        R, point, sh, bt, counts = g.version_results(spec, 1000, 1000, g.WORK)
        inputs[v] = (R.features, point[0], sh[0], bt[0], bt, sh)
        val += validation_rows(v, R.features, point[0], sh[0], bt[0], 1000)
        log(f"version {v}: checks {sum(r['ok'] for r in val if r['version'] == v)}/{sum(1 for r in val if r['version'] == v)} ok")
    g.write_csv(OUT / "followup_R_validation.csv", val)
    if not all(r["ok"] for r in val):
        log("validation FAILED: no R table is written; rerun the version with the G seeds (plan 15c)")
        sys.exit(2)
    w, rel, cell = reliability_weights(g.FEATURES)
    for v, (features, point, shuf, boot, bt, sh) in inputs.items():
        summ += summary_rows(v, features, point, shuf, boot, 1000)
        het += heterogeneity_rows(v, features, point, boot)
        cnt.append(dict(version=v, label=VERSION_LABEL[v], features=len(features), shuffle_replicates=shuf.shape[0], redraw_replicates=boot.shape[0],
                        redraws_with_all_16_features_finite=int(np.isfinite(boot).all(axis=(1, 2)).sum()), shuffles_with_all_16_features_finite=int(np.isfinite(shuf).all(axis=(1, 2)).sum()),
                        failed_fits_in_redraws=int(bt[2].sum()), validation_rows=sum(1 for r in val if r["version"] == v), validation_rows_ok=sum(r["ok"] for r in val if r["version"] == v)))
    wrows = [dict(feature=f, family=g.FAM_OF[f], reliability_one_stretch=float(rel[i]), weight_R1=1.0 / len(g.FEATURES),
                  weight_R2=float(weight_sets(g.FEATURES)[1][2][i]), weight_R3=float(w[i]), cell_used=cell) for i, f in enumerate(g.FEATURES)]
    g.write_csv(OUT / "followup_R_summaries.csv", summ)
    g.write_csv(OUT / "followup_R_heterogeneity.csv", het)
    g.write_csv(OUT / "followup_R_weights.csv", wrows)
    g.write_csv(OUT / "followup_R_counts.csv", cnt)
    cells, bad = g.se.check_numbers_only([OUT / f"followup_R_{n}.csv" for n in ("summaries", "heterogeneity", "weights", "counts", "validation")])
    log(f"numbers-only check: {cells} cells, {bad} not numbers or fixed labels")
    if bad:
        sys.exit("an R table holds text that is not a fixed label")
    g.add_manifest(OUT, dict(step="15c R (versions 0, 4)", runtime_seconds=round(time.time() - t0), versions=g.versions_info(), code_hashes=g.code_hashes(("followup_r.py",)),
                             label="added after the main run, after review"))
    log("tables written")
if __name__ == "__main__":
    main()
