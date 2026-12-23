"""Follow-up Q (research plan 15b; plan analysis A of the Review 1 revision; added after the main run, after review).
Held-out prediction gain of the other-calls profile, per clock bin and feature. gain = 1 - SSE1 / SSE0, pooled over 10 person-level folds, where model 1 is
y ~ intercept + own pattern and model 0 is y ~ intercept, both ordinary least squares fitted on the stretches of the bin in the other 9 folds. The data, bins,
z-scoring, own pattern and eligibility are those of follow-up G (src/followup_g.py); the mixed model is not used (no partner or conversation adjustment).
Folds: people are split into 10 folds at random (a seeded permutation, fold = rank mod 10); all stretches of a person, and all copies of a re-drawn person, stay in one
fold. A re-draw replicate draws people (as in G) and its own fold assignment; a drawn copy takes the fold of the original person. A shuffle replicate permutes the
stretch order inside each call (as in G, shared keys) and draws its own fold assignment.
Seeds   SeedSequence([20270101, 81, kind, r]); kind 0 point fit (fold assignment from r = 0), 1 shuffle replicate, 2 re-draw replicate. One generator per replicate; its
        first draw is the keys (shuffle) or the people (re-draw), its second draw the fold assignment.
        Validation (the plan names the generator but no seeds): SeedSequence([20270101, 81, 3, feature, dataset]); draws in order person, partner, conversation,
        residual, person-call (followup_i.standard_draws), then the fold assignment, then (shuffled-pattern check) a permutation of the calls.
Modes   validate   planted-answer checks of plan 15b on the real layout (generator of src/followup_i.py), writes followup_Q_validation.csv; exit code 2 if a check fails
        run        point fit, 1,000 shuffles, 1,000 re-draws, tables Q1 to Q3; refuses to run when the validation file does not show a pass
Usage   STUDY1_MAIN_RUN=1 OMP_NUM_THREADS=1 .venv/bin/python src/followup_q.py validate
        STUDY1_MAIN_RUN=1 OMP_NUM_THREADS=1 .venv/bin/python src/followup_q.py run
"""
from __future__ import annotations
import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path
import numpy as np
import polars as pl
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import exp2_minutes as e2  # noqa: E402
import followup_g as g  # noqa: E402
SEED0 = g.SEED0
CODE_Q = 81                                   # ASCII "Q"
K_FOLDS = 10
LATER_MIN_GAIN = 0.01                         # plan 15b: a feature ratio is reported only if the later gain is above 0.01 in at least 97.5% of re-draws
OUT = g.OUT
# fixed text labels of the output tables (study_exps.check_numbers_only counts any other non-numeric cell as a violation)
LABELS = ({"held_out_gain", "1_constant_pattern_no_bin_trend", "2_gain_with_real_and_shuffled_own_pattern", "info_gain_by_bin", "info_settings",
           "interval_of_contrast_over_datasets_contains_0", "mean_contrast_within_0_01_of_0", "real_own_pattern_mean_gain_lower_limit_at_least_0",
           "shuffled_own_pattern_mean_gain_upper_limit_at_most_0_005", "datasets_per_feature", "features", "folds"} | {f"bin_{b}_real_own_pattern_16_feature_mean" for b in range(20)})
g.se.LABELS |= LABELS
# validation thresholds (fixed here before any run; the plan states the checks in words)
VAL_MAX_CONTRAST = 0.01                       # |mean contrast| within 0.01 of 0 (plan 15b check 1)
VAL_SHUFFLED_UPPER = 0.005                    # shuffled own pattern: upper 95% limit of the mean gain at most 0.005 ("approximately 0 or slightly negative")
# ------------------------------------------------------------------------------------------------ the statistic
def fold_assign(rng, n, k=K_FOLDS):
    """Fold of each of n people: a random permutation, rank mod k (folds differ in size by at most one person)."""
    fold = np.empty(n, int)
    fold[rng.permutation(n)] = np.arange(n) % k
    return fold
def pooled_gain(x, y, w, fold, k=K_FOLDS):
    """Held-out gain of y ~ 1 + x over y ~ 1, pooled over k folds: 1 - sum SSE1 / sum SSE0. Rows carry weights w (copies of re-drawn people). Each fold is
    predicted from the other k - 1 folds. nan if any training set has fewer than 3 weighted rows or no spread in x."""
    def s(v):
        return np.bincount(fold, v, k)
    n_, sx, sy, sxx, sxy, syy = s(w), s(w * x), s(w * y), s(w * x * x), s(w * x * y), s(w * y * y)
    tn, tx, ty, txx, txy = (a.sum() - a for a in (n_, sx, sy, sxx, sxy))
    with np.errstate(invalid="ignore", divide="ignore"):
        cxx, cxy = txx - tx * tx / tn, txy - tx * ty / tn
        b = cxy / cxx
        a = (ty - b * tx) / tn
        a0 = ty / tn
        sse1 = syy - 2 * a * sy - 2 * b * sxy + a * a * n_ + 2 * a * b * sx + b * b * sxx
        sse0 = syy - 2 * a0 * sy + a0 * a0 * n_
    if not (np.all(tn >= 3) and np.all(cxx > 1e-12)) or sse0.sum() <= 0:
        return np.nan
    return float(1.0 - sse1.sum() / sse0.sum())
class QFeat:
    """One feature's stretches (rows with a defined own pattern), as `followup_g.FeatRun` holds them, without any model fit."""
    def __init__(self, M, f, minp=g.MIN_PEOPLE, max_bin=g.MAX_BIN, prep=None):
        P = prep or g._prep(M, f, minp, max_bin)
        sel = P["ok"]
        W = P["W"]
        self.f = f
        self.y, self.x, self.mi, self.lp = P["y"][sel], P["own"][sel], P["mi"][sel], P["gp"][sel]
        self.bin, self.call = W["bin"][sel], W["call"][sel]
        self.B = W["n_bins"]
        self.order = np.argsort(self.call, kind="stable")
        self.rows = [np.where(self.bin == b)[0] for b in range(self.B)]
        self.people_bin = [int(np.unique(self.lp[r]).size) for r in self.rows]
        self.stretches_bin = [int(r.size) for r in self.rows]
    def shuffled_y(self, keys):
        """The shuffle of follow-up G: inside each call the values take the order of the shared keys (own pattern unchanged)."""
        kf = keys[self.mi]
        perm = np.lexsort((kf[self.order], self.call[self.order]))
        ys = np.empty_like(self.y)
        ys[self.order] = self.y[self.order][perm]
        return ys
    def gains(self, fold_of_person, weight_of_person=None, y=None):
        y = self.y if y is None else y
        out = np.empty(self.B)
        for b, r in enumerate(self.rows):
            w = np.ones(r.size) if weight_of_person is None else weight_of_person[self.lp[r]]
            out[b] = pooled_gain(self.x[r], y[r], w, fold_of_person[self.lp[r]])
        return out
class QRunner:
    def __init__(self, M, features=None, minp=g.MIN_PEOPLE, max_bin=g.MAX_BIN):
        self.features = list(features or g.FEATURES)
        self.n_master = M.height
        self.n = int(M["_pid"].max()) + 1
        self.feats = [QFeat(M, f, minp, max_bin) for f in self.features]
        Bs = {x.B for x in self.feats}
        if len(Bs) != 1:
            raise RuntimeError(f"features have different numbers of bins: {Bs}")
        self.B = Bs.pop()
    def point(self):
        fold = fold_assign(np.random.default_rng(np.random.SeedSequence([SEED0, CODE_Q, 0, 0])), self.n)
        return np.array([x.gains(fold) for x in self.feats])
    def shuffle_rep(self, rng):
        keys = rng.random(self.n_master)
        fold = fold_assign(rng, self.n)
        return np.array([x.gains(fold, None, x.shuffled_y(keys)) for x in self.feats])
    def redraw_rep(self, rng):
        pick = rng.integers(0, self.n, self.n)
        fold = fold_assign(rng, self.n)
        w = np.bincount(pick, minlength=self.n).astype(float)
        return np.array([x.gains(fold, w) for x in self.feats])
    def replicates(self, kind, n, log=print):
        out = np.empty((n, len(self.feats), self.B))
        t0 = time.time()
        for r in range(n):
            rng = np.random.default_rng(np.random.SeedSequence([SEED0, CODE_Q, kind, r]))
            out[r] = self.shuffle_rep(rng) if kind == 1 else self.redraw_rep(rng)
            if (r + 1) % 200 == 0:
                log(f"  kind {kind}: {r + 1}/{n} elapsed {time.time() - t0:.0f}s")
        return out
# ------------------------------------------------------------------------------------------------ tables Q1 to Q3
def row_stats(features, point, shuf, boot, n_shuffle):
    """Series rows (Q1) and contrast rows (Q2) for the 16-feature mean, each family and each feature. gain scale; first bin 0, later bins 1..B-1."""
    series, contrast = [], []
    B = point.shape[1]
    for rt, name, idx in g.row_defs(features):
        P_b, S_b, B_b = point[idx].mean(axis=0), shuf[:, idx, :].mean(axis=1), boot[:, idx, :].mean(axis=1)
        for b in range(B):
            lo, hi = g.pct(B_b[:, b])
            series.append(dict(row_type=rt, name=name, curve="held_out_gain", bin=b, minute_start=3.0 * b, gain=float(P_b[b]), lo=lo, hi=hi,
                               replicates_valid=int(np.isfinite(B_b[:, b]).sum())))
            sv = S_b[:, b]
            series.append(dict(row_type=rt, name=name, curve="shuffled_order", bin=b, minute_start=3.0 * b, gain=float(np.nanmean(sv)) if np.isfinite(sv).any() else np.nan,
                               lo=np.nan, hi=np.nan, replicates_valid=int(np.isfinite(sv).sum())))
        lat = lambda x: x[..., 1:].mean(axis=-1)
        f_p, f_s, f_b = P_b[0], S_b[:, 0], B_b[:, 0]
        l_p, l_s, l_b = lat(P_b), lat(S_b), lat(B_b)
        C_p, C_s, C_b = l_p - f_p, l_s - f_s, l_b - f_b
        ratio_b = f_b / l_b
        ok = np.isfinite(l_b)
        share = float((l_b[ok] > LATER_MIN_GAIN).mean()) if ok.any() else np.nan
        defined = bool(rt != "feature" or (np.isfinite(share) and share >= 0.975))
        clo, chi = g.pct(C_b)
        qlo, qhi = g.pct(ratio_b)
        pC = g.p_up(C_s, C_p, n_shuffle)
        mult = g.MULT[rt]
        contrast.append(dict(row_type=rt, name=name, n_features=len(idx), n_boot_valid=int(np.isfinite(C_b).sum()), n_boot_total=int(C_b.size),
                             n_shuffle_valid=int(np.isfinite(C_s).sum()), gain_first=float(f_p), later_level=float(l_p), later_gain_above_0_01_share=share,
                             ratio_defined=defined, ratio=float(f_p / l_p) if defined else np.nan, ratio_lo=qlo if defined else np.nan,
                             ratio_hi=qhi if defined else np.nan, ratio_lo_at_least_0_90=bool(defined and qlo >= 0.90),
                             shortfall_consistent=(1 - qlo) if defined else np.nan, contrast_C=float(C_p), C_lo=clo, C_hi=chi,
                             C_hi_share_of_later=float(chi / l_p) if l_p > 0 else np.nan, C_p_shuffle=pC, C_p_corrected=min(1.0, pC * mult),
                             buildup_claimed=bool(clo > 0 and min(1.0, pC * mult) <= 0.05)))
    return series, contrast
# ------------------------------------------------------------------------------------------------ validation (planted answer on the real layout)
def validate_rows(n_datasets=200, features=None, log=print):
    """Plan 15b validation: constant pattern (a = 1), variances as measured (followup_I_variances.csv, version without the person-call term), real layout.
    (1) 16-feature held-out gain shows no bin trend; (2) gain is positive with the own pattern and about 0 with a shuffled own pattern."""
    import followup_i as fi
    ctx = fi._context()
    var = json.loads((fi.WORK / "variances.json").read_text())
    feats = list(features or g.FEATURES)
    gain_real, gain_shuf = [], []                                     # [dataset][feature] -> gains per bin
    B = None
    for f in feats:
        fidx = g.FEATURES.index(f)
        FL = fi.FeatureLayout(ctx["M"], f, ctx["layout_calls"], ctx["table_calls"])
        W = FL.W
        B = W["n_bins"]
        call = W["call"]
        gr, gs = [], []
        for d in range(n_datasets):
            rng = np.random.default_rng(np.random.SeedSequence([SEED0, CODE_Q, 3, fidx, d]))
            z = fi.standard_draws(rng, W)
            y = fi.planted_values(W, z, var[f]["base"], np.ones(B), False)
            fold = fold_assign(rng, W["n_people"])
            own = e2.patterns(W, y)[0]
            xc = np.zeros(W["n_calls"])
            xc[call] = own
            xs = xc[rng.permutation(W["n_calls"])][call]
            gr.append(_layout_gains(W, y, own, fold))
            gs.append(_layout_gains(W, y, xs, fold))
        gain_real.append(gr); gain_shuf.append(gs)
        log(f"  validation feature {f} done")
    gr, gs = np.array(gain_real), np.array(gain_shuf)                 # [feature, dataset, bin]
    mr, ms = gr.mean(axis=0), gs.mean(axis=0)                          # 16-feature mean per dataset and bin
    rows = []
    cd = mr[:, 1:].mean(axis=1) - mr[:, 0]
    lo, hi = g.pct(cd)
    ok1a, ok1b = bool(lo <= 0 <= hi), bool(abs(cd.mean()) <= VAL_MAX_CONTRAST)
    rows += [dict(check="1_constant_pattern_no_bin_trend", item="interval_of_contrast_over_datasets_contains_0", value=float(cd.mean()), lo=lo, hi=hi, threshold=0.0, ok=ok1a),
             dict(check="1_constant_pattern_no_bin_trend", item="mean_contrast_within_0_01_of_0", value=float(cd.mean()), lo=lo, hi=hi, threshold=VAL_MAX_CONTRAST, ok=ok1b)]
    for lab, m, test in (("real_own_pattern", mr, "lower"), ("shuffled_own_pattern", ms, "upper")):
        per = np.nanmean(m, axis=1)
        se_ = float(np.nanstd(per, ddof=1) / np.sqrt(per.size))
        mean = float(np.nanmean(per))
        if test == "lower":
            ok, thr = bool(mean - 1.96 * se_ >= 0.0), 0.0
        else:
            ok, thr = bool(mean + 1.96 * se_ <= VAL_SHUFFLED_UPPER), VAL_SHUFFLED_UPPER
        rows.append(dict(check="2_gain_with_real_and_shuffled_own_pattern", item=f"{lab}_mean_gain_{'lower_limit_at_least_0' if test == 'lower' else 'upper_limit_at_most_0_005'}",
                         value=mean, lo=mean - 1.96 * se_, hi=mean + 1.96 * se_, threshold=thr, ok=ok))
    for b in range(B):
        rows.append(dict(check="info_gain_by_bin", item=f"bin_{b}_real_own_pattern_16_feature_mean", value=float(mr[:, b].mean()), lo=g.pct(mr[:, b])[0], hi=g.pct(mr[:, b])[1],
                         threshold=np.nan, ok=True))
    rows += [dict(check="info_settings", item=k, value=float(v), lo=np.nan, hi=np.nan, threshold=np.nan, ok=True)
             for k, v in (("datasets_per_feature", n_datasets), ("features", len(feats)), ("folds", K_FOLDS))]
    return rows
def _layout_gains(W, y, x, fold):
    ok = np.isfinite(x)
    out = np.empty(W["n_bins"])
    for b in range(W["n_bins"]):
        r = np.where(ok & (W["bin"] == b))[0]
        out[b] = pooled_gain(x[r], y[r], np.ones(r.size), fold[W["person"][r]])
    return out
# ------------------------------------------------------------------------------------------------ driver
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["validate", "run"])
    ap.add_argument("--shuffles", type=int, default=1000)
    ap.add_argument("--redraws", type=int, default=1000)
    ap.add_argument("--datasets", type=int, default=200)
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args(argv)
    if os.environ.get("STUDY1_MAIN_RUN") != "1":
        sys.exit("set STUDY1_MAIN_RUN=1 (the main-cohort tables are read)")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    log = lambda s: print(time.strftime("%H:%M:%S"), s, flush=True)
    t0 = time.time()
    if a.mode == "validate":
        rows = validate_rows(a.datasets, log=log)
        g.write_csv(out / "followup_Q_validation.csv", rows)
        bad = [r for r in rows if not r["ok"]]
        log(f"validation: failing checks: {[r['item'] for r in bad]}")
        sys.exit(2 if bad else 0)
    val = out / "followup_Q_validation.csv"
    if not val.exists() or any(r["ok"] != "True" for r in csv.DictReader(open(val))):
        sys.exit("followup_Q_validation.csv is missing or shows a failed check: Q is not run (plan 15b)")
    M = g.load_master(g.MAIN_TABLE)
    R = QRunner(M)
    point = R.point()
    sh = R.replicates(1, a.shuffles, log)
    bt = R.replicates(2, a.redraws, log)
    series, contrast = row_stats(R.features, point, sh, bt, a.shuffles)
    counts = [dict(feature=f, bin=b, people=x.people_bin[b], stretches=x.stretches_bin[b], folds=K_FOLDS, shuffle_replicates=a.shuffles, redraw_replicates=a.redraws,
                   redraws_gain_not_finite=int((~np.isfinite(bt[:, i, b])).sum()), shuffles_gain_not_finite=int((~np.isfinite(sh[:, i, b])).sum()))
              for i, (f, x) in enumerate(zip(R.features, R.feats)) for b in range(R.B)]
    g.write_csv(out / "followup_Q_gain_by_bin.csv", series)
    g.write_csv(out / "followup_Q_gain_contrast.csv", contrast)
    g.write_csv(out / "followup_Q_counts.csv", counts)
    cells, bad = g.se.check_numbers_only([out / f"followup_Q_{n}.csv" for n in ("gain_by_bin", "gain_contrast", "counts", "validation")])
    log(f"numbers-only check: {cells} cells, {bad} not numbers or fixed labels")
    if bad:
        sys.exit("a Q table holds text that is not a fixed label")
    g.add_manifest(out, dict(step="15b Q", shuffles=a.shuffles, redraws=a.redraws, seed=f"SeedSequence([{SEED0}, {CODE_Q}, kind, r])", runtime_seconds=round(time.time() - t0),
                             versions=g.versions_info(), code_hashes=g.code_hashes(("followup_q.py",)), label="added after the main run, after review"))
    log("tables written")
if __name__ == "__main__":
    main()
