"""Follow-up W0 (research plan 16a; added after the main run, after review; the main results are unchanged).
Counts, time quantiles and the measured inputs of the W1 and W2 simulations. Reads the stretch table and the layout; no corpus text.
W0-1  midpoint minute of the stretches at positions 1 to 6 (quantiles 5, 25, 50, 75, 95), per feature for the first stretch, and the share of sides whose
      first stretch has its midpoint in clock bin 0 (minute below 3). The stretch START minute is not stored in the stretch table (the build keeps the
      midpoint tag `minute` only: src/e2e_features.py line 70, tag_min = time of the middle word / 60); it is reported as not available, not rebuilt.
W0-2  sides in the cohort layout, sides with at least one 250-word stretch, sides whose first stretch lies after the 0 to 33 minute range, and
      the sides the estimator uses.
W0-3  sides with positions 1 to 3 and 1 to 6 (i_rate table, stretches with a defined own pattern), people with such a side, reference stretches per side.
W0-4  connected components of the graph of cohort people linked by a shared conversation.
W0-5  measured inputs, per feature, on the stretch-order table of follow-up P (positions 1 to 6; z-scores and own patterns of follow-up G; the rows the
      estimator uses, i.e. stretches with a defined own pattern):
      (a) one pooled exact-REML fit y = position mean + (1|person) + (1|partner) + (1|conversation) + (1|person-call) + residual (the I-call model of
          follow-up I with a fixed mean per position): the five variance components, and m_{p,f} = the fitted position means. The plain mean of y at each
          position is written beside them.
      (b) phi_f, the lag-1 autocorrelation of the within-side residual. Let e = y - fitted position mean - conditional modes of person, partner and
          conversation (the person-call mode is NOT removed). Within a side, under e = c + u with c constant in the side (variance v_c) and u AR(1) with
          coefficient phi and variance s: E[e_p e_p] = v_c + s, E[e_p e_{p+1}] = v_c + phi s, E[e_p e_{p+2}] = v_c + phi^2 s. With the moments v0, c1, c2
          (means over all within-side pairs at lag 0, 1, 2 of the e centred on their overall mean): phi = (c1 - c2) / (v0 - c1). This separates the
          side-constant part from the serial part; a lag-1 correlation of residuals after removing the person-call mode would be biased negative by the
          within-side centring.
      (c) tau_f, the dispersion of speakers' noisiness: r = y - fitted mean - all five conditional modes (person-call included); per person with at least 4
          stretches, s_i^2 = mean of r^2 over the person's stretches, n_i = number of stretches; tau^2 = var_i(log s_i) - mean_i(1 / (2 (n_i - 1))) (the
          sampling variance of the log of a standard deviation with n_i - 1 degrees of freedom), tau = sqrt(max(tau^2, 0)).
      (d) R_person: per person the mean of y over the person's stretches, per feature; between-person covariance = covariance of the person means across
          people minus the mean over people of (within-person covariance of the stretch values / n_i) (the matrix form of the reliability correction; its
          diagonal is the reliability-corrected person variance); pairwise over people with values on both features; converted to a correlation and, if
          needed, replaced by the nearest positive semi-definite correlation matrix (eigenvalues clipped at 1e-6 and rescaled to unit diagonal).
      (e) R_within: correlation across features of r (c), over the stretches present for both features (pairwise), nearest positive semi-definite as (d).
      phi = median of phi_f, tau = median of tau_f; the W1 components are the median over the 16 features of each component, rescaled to total 1.
Validation  the people and stretches by position equal followup_P_counts.csv (version 0); var_person of the 14 gap-free features is within a factor of 1.5
      of followup_I_variances.csv (person-call version, clock-bin table). A failure is reported (exit code 2); nothing is repaired.
Seeds  none (no random numbers).
Usage  STUDY1_MAIN_RUN=1 OMP_NUM_THREADS=1 .venv/bin/python src/followup_w0.py [--out DIR]
"""
from __future__ import annotations
import argparse
import csv
import os
import sys
import time
from pathlib import Path
import numpy as np
import polars as pl
import scipy.sparse as sp
import scipy.sparse.linalg as spla
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import followup_g as g  # noqa: E402
import followup_p as fp  # noqa: E402
OUT = g.OUT
LAYOUT = ROOT / "data/derived/layout_candor_main.parquet"
QS = (5, 25, 50, 75, 95)
GAPLESS = [f for f in g.FEATURES if f not in ("um_ratio", "speech_rate")]
LABELS = {"midpoint_minute", "start_minute_not_stored", "first_stretch_midpoint_minute", "share_first_stretch_in_bin0", "sides_in_layout",
          "sides_with_a_250_word_stretch", "sides_without_stretch_fewer_than_250_retained_words", "sides_without_stretch_other",
          "sides_first_stretch_midpoint_at_or_after_minute_33", "sides_used_by_the_estimator",
          "sides_positions_1_to_3", "sides_positions_1_to_6", "people_with_a_side_positions_1_to_3", "people_with_a_side_positions_1_to_6",
          "reference_stretches_per_side", "reference_words_per_side", "components", "largest_component_people", "largest_component_share",
          "cohort_people", "cohort_people_with_cohort_partner", "var_person", "var_partner", "var_conversation", "var_person_call", "var_residual",
          "phi", "tau", "position_mean_fitted", "position_mean_plain", "median_over_features", "w1_component_rescaled", "R_person", "R_within",
          "counts_vs_P", "var_person_vs_I_call", "people", "stretches", "mean", "q5", "q25", "q50", "q75", "q95", "all_positions",
          "nearest_psd_used", "converged", "on_boundary"}
g.se.LABELS |= LABELS
def log(s):
    print(time.strftime("%H:%M:%S"), s, flush=True)
# ------------------------------------------------------------------------------------------------ stretch-order tables
def feature_table(M, f):
    """The follow-up P position table of one feature: rows the estimator uses (defined own pattern, position 1 to 6). Returns dict of arrays."""
    P = fp.position_prep(M, f)
    W, ok = P["W"], P["ok"]
    d = P["d"].filter(pl.Series(P["keep"]))
    minute = d["minute"].to_numpy()
    return dict(y=P["y"][ok], person=W["person"][ok], partner=W["partner"][ok], conv=W["conv"][ok], call=W["call"][ok], pos=W["bin"][ok] + 1,
                minute=minute[ok], mi=P["mi"][ok], gp=P["gp"][ok], n_pos=W["n_bins"])
def pooled_fit(T):
    """Pooled REML of the I-call model with a fixed mean per position; returns components, fitted position means and conditional modes."""
    import crossed_reml as cr
    X = np.column_stack([(T["pos"] == p).astype(float) for p in range(1, T["n_pos"] + 1)])
    facs = [T["person"], T["partner"], T["conv"], T["call"]]
    D = cr.Crossed(X, facs)
    fit = D.fit(T["y"])
    lam = fit["theta"][D.fac_of]
    resid_fixed = T["y"] - X @ fit["beta"]
    A = (sp.diags(lam) @ D.ZtZ @ sp.diags(lam) + sp.identity(D.q)).tocsc()
    b = lam * spla.spsolve(A, lam * (D.Z.T @ resid_fixed))        # conditional modes of all levels, in data units
    off = np.cumsum([0] + D.sizes)
    part = [D.Z[:, off[k]:off[k + 1]] @ b[off[k]:off[k + 1]] for k in range(4)]
    e_side = resid_fixed - part[0] - part[1] - part[2]                       # person-call mode kept (for phi)
    r_full = e_side - part[3]                                                # all modes removed (for tau and R_within)
    comp = dict(var_person=fit["var"][0], var_partner=fit["var"][1], var_conversation=fit["var"][2], var_person_call=fit["var"][3],
                var_residual=fit["sigma2"], converged=fit["converged"], on_boundary=bool(np.any(fit["theta"] < 1e-4)))
    return comp, fit["beta"], e_side, r_full
def phi_moment(e, call, pos):
    """phi = (c1 - c2) / (v0 - c1) from within-side moments at lags 0, 1, 2 (header (b)); positions are consecutive within a side."""
    e = e - e.mean()
    key = call.astype(np.int64) * 100 + pos
    idx = {int(k): i for i, k in enumerate(key)}
    def lag(k):
        prod = [e[i] * e[idx[int(kk + k)]] for i, kk in enumerate(key) if int(kk + k) in idx]
        return float(np.mean(prod)), len(prod)
    v0 = float(np.mean(e * e))
    (c1, n1), (c2, n2) = lag(1), lag(2)
    return (c1 - c2) / (v0 - c1), v0, c1, c2, n1, n2
def tau_moment(r, person):
    n = np.bincount(person)
    ss = np.bincount(person, r * r)
    ok = n >= 4
    s = np.sqrt(ss[ok] / n[ok])
    t2 = float(np.var(np.log(s)) - np.mean(1.0 / (2.0 * (n[ok] - 1))))
    return float(np.sqrt(max(t2, 0.0))), t2, int(ok.sum())
def nearest_psd_corr(C):
    w, V = np.linalg.eigh((C + C.T) / 2)
    if w.min() >= 1e-6:
        return C, False
    w = np.clip(w, 1e-6, None)
    X = V @ np.diag(w) @ V.T
    d = np.sqrt(np.diag(X))
    return X / np.outer(d, d), True
def person_cov(tabs, feats, n_people):
    """Between-person covariance matrix of header (d), pairwise."""
    nf = len(feats)
    # stretch-level matrix over the union of stretches (key = master row number), nan where a feature lacks the stretch
    keys = np.unique(np.concatenate([tabs[f]["mi"] for f in feats]))
    Y = np.full((keys.size, nf), np.nan)
    pid = np.full(keys.size, -1)
    for j, f in enumerate(feats):
        loc = np.searchsorted(keys, tabs[f]["mi"])
        Y[loc, j] = tabs[f]["y"]
        pid[loc] = tabs[f]["gp"]
    C = np.empty((nf, nf))
    for a in range(nf):
        for b in range(a, nf):
            m = np.isfinite(Y[:, a]) & np.isfinite(Y[:, b])
            p = pid[m]
            n = np.bincount(p, minlength=n_people).astype(float)
            sa, sb = np.bincount(p, Y[m, a], n_people), np.bincount(p, Y[m, b], n_people)
            sab = np.bincount(p, Y[m, a] * Y[m, b], n_people)
            k = n >= 2
            ma, mb = sa[k] / n[k], sb[k] / n[k]
            between = np.mean((ma - ma.mean()) * (mb - mb.mean())) * k.sum() / (k.sum() - 1)
            within = (sab[k] - n[k] * ma * mb) / (n[k] - 1)              # within-person covariance of the stretch values
            C[a, b] = C[b, a] = between - np.mean(within / n[k])
    return C, Y, pid, keys
def within_corr(tabs, feats, keys, rfull):
    nf = len(feats)
    R = np.full((keys.size, nf), np.nan)
    for j, f in enumerate(feats):
        R[np.searchsorted(keys, tabs[f]["mi"]), j] = rfull[f]
    C = np.eye(nf)
    for a in range(nf):
        for b in range(a + 1, nf):
            m = np.isfinite(R[:, a]) & np.isfinite(R[:, b])
            C[a, b] = C[b, a] = float(np.corrcoef(R[m, a], R[m, b])[0, 1])
    return C
# ------------------------------------------------------------------------------------------------ W0-1 to W0-4
def quantile_row(quantity, position, feature, x):
    q = np.percentile(x, QS) if x.size else [np.nan] * 5
    return dict(quantity=quantity, position=position, feature=feature, n=int(x.size), mean=float(np.mean(x)) if x.size else np.nan,
                **{f"q{k}": float(v) for k, v in zip(QS, q)})
def time_rows(tabs):
    rows = []
    T = tabs["i_rate"]
    for p in range(1, 7):
        rows.append(quantile_row("midpoint_minute", p, "i_rate", T["minute"][T["pos"] == p]))
    rows.append(dict(quantity="start_minute_not_stored", position="all_positions", feature="all", n=0))
    for f in g.FEATURES:
        T = tabs[f]
        first = T["minute"][T["pos"] == 1]
        rows.append(quantile_row("first_stretch_midpoint_minute", 1, f, first))
        rows.append(dict(quantity="share_first_stretch_in_bin0", position=1, feature=f, n=int(first.size), mean=float(np.mean(first < 3.0))))
    return rows
def side_rows(M, T):
    """Sides of the layout -> sides with a 250-word stretch -> sides with a stretch in the 0 to 33 minute range of follow-up G (the range applied before
    positions are counted) -> sides with a stretch the estimator uses (defined own pattern). Counts only."""
    L = pl.read_parquet(LAYOUT)
    have = M.select(["person", "conv"]).unique().height
    zero = int((L["n_win"] == 0).sum())
    first = M.group_by(["person", "conv"]).agg(pl.col("minute").min().alias("m0"))
    late = int((first["m0"] >= 3.0 * (g.MAX_BIN + 1)).sum())
    used = int(np.unique(T["call"]).size)
    return [dict(quantity="sides_in_layout", value=L.height), dict(quantity="sides_with_a_250_word_stretch", value=have),
            dict(quantity="sides_without_stretch_fewer_than_250_retained_words", value=zero),
            dict(quantity="sides_first_stretch_midpoint_at_or_after_minute_33", value=late),
            dict(quantity="sides_used_by_the_estimator", value=used),
            dict(quantity="sides_without_stretch_other", value=int(L.height - zero - late - used))]
def complete_rows(T):
    calls = np.unique(T["call"])
    pres = np.zeros((int(T["call"].max()) + 1, 7), bool)
    pres[T["call"], T["pos"]] = True
    c13, c16 = pres[:, 1:4].all(axis=1), pres[:, 1:7].all(axis=1)
    side_person = np.zeros(pres.shape[0], int)
    side_person[T["call"]] = T["gp"]
    # reference stretches of a side = the person's stretches (this table) in the person's other calls
    n_side = np.bincount(T["call"], minlength=pres.shape[0])
    n_person = np.bincount(T["gp"])
    ref = (n_person[side_person] - n_side)[calls]
    rows = [dict(quantity="sides_positions_1_to_3", value=int(c13[calls].sum())), dict(quantity="sides_positions_1_to_6", value=int(c16[calls].sum())),
            dict(quantity="people_with_a_side_positions_1_to_3", value=int(np.unique(side_person[c13]).size)),
            dict(quantity="people_with_a_side_positions_1_to_6", value=int(np.unique(side_person[c16]).size))]
    for name, x in (("reference_stretches_per_side", ref.astype(float)), ("reference_words_per_side", 250.0 * ref)):
        q = np.percentile(x, QS)
        rows.append(dict(quantity=name, value=float(x.mean()), **{f"q{k}": float(v) for k, v in zip(QS, q)}))
    return rows
def graph_rows():
    L = pl.read_parquet(LAYOUT)
    people = np.unique(L["person"].to_numpy())
    idx = {int(p): i for i, p in enumerate(people)}
    par_ = list(range(people.size))
    def find(a):
        while par_[a] != a:
            par_[a] = par_[par_[a]]
            a = par_[a]
        return a
    linked = set()
    for p, q, inn in zip(L["person"].to_list(), L["partner"].to_list(), L["partner_in_cohort"].to_list()):
        if inn and int(q) in idx:
            a, b = find(idx[int(p)]), find(idx[int(q)])
            par_[a] = b
            linked |= {idx[int(p)], idx[int(q)]}
    roots = np.array([find(i) for i in range(people.size)])
    sizes = np.bincount(np.unique(roots, return_inverse=True)[1])
    return [dict(quantity="cohort_people", value=int(people.size)), dict(quantity="cohort_people_with_cohort_partner", value=len(linked)),
            dict(quantity="components", value=int(sizes.size)), dict(quantity="largest_component_people", value=int(sizes.max())),
            dict(quantity="largest_component_share", value=float(sizes.max() / people.size))]
# ------------------------------------------------------------------------------------------------ main
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--table", default=str(g.MAIN_TABLE))
    a = ap.parse_args(argv)
    if os.environ.get("STUDY1_MAIN_RUN") != "1":
        sys.exit("set STUDY1_MAIN_RUN=1 (the main-cohort tables are read)")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    M = g.load_master(a.table)
    tabs = {f: feature_table(M, f) for f in g.FEATURES}
    n_people = int(M["_pid"].max()) + 1
    log("tables built")
    g.write_csv(out / "followup_W0_time_quantiles.csv", time_rows(tabs))
    g.write_csv(out / "followup_W0_sides.csv", side_rows(M, tabs["i_rate"]))
    g.write_csv(out / "followup_W0_complete_sides.csv", complete_rows(tabs["i_rate"]))
    g.write_csv(out / "followup_W0_components_graph.csv", graph_rows())
    # W0-5
    inputs, rfull = [], {}
    comp_names = ["var_person", "var_partner", "var_conversation", "var_person_call", "var_residual"]
    per = {}
    for f in g.FEATURES:
        T = tabs[f]
        ts = time.time()
        comp, beta, e_side, r_full = pooled_fit(T)
        phi, v0, c1, c2, n1, n2 = phi_moment(e_side, T["call"], T["pos"])
        tau, t2, ntau = tau_moment(r_full, T["gp"])
        rfull[f] = r_full
        per[f] = dict(comp, phi=phi, tau=tau)
        for k in comp_names:
            inputs.append(dict(feature=f, quantity=k, position="all_positions", value=float(comp[k])))
        inputs += [dict(feature=f, quantity="converged", position="all_positions", value=comp["converged"]),
                   dict(feature=f, quantity="on_boundary", position="all_positions", value=comp["on_boundary"]),
                   dict(feature=f, quantity="phi", position="all_positions", value=phi, v0=v0, c1=c1, c2=c2, pairs_lag1=n1, pairs_lag2=n2),
                   dict(feature=f, quantity="tau", position="all_positions", value=tau, tau2_raw=t2, people_used=ntau)]
        for p in range(1, T["n_pos"] + 1):
            inputs.append(dict(feature=f, quantity="position_mean_fitted", position=p, value=float(beta[p - 1])))
            inputs.append(dict(feature=f, quantity="position_mean_plain", position=p, value=float(T["y"][T["pos"] == p].mean())))
        log(f"  {f}: fit {time.time() - ts:.1f}s phi {phi:.3f} tau {tau:.3f} converged {comp['converged']}")
    med = {k: float(np.median([per[f][k] for f in g.FEATURES])) for k in comp_names + ["phi", "tau"]}
    tot = sum(med[k] for k in comp_names)
    for k in comp_names + ["phi", "tau"]:
        inputs.append(dict(feature="all", quantity=k, position="median_over_features", value=med[k]))
    for k in comp_names:
        inputs.append(dict(feature="all", quantity=k, position="w1_component_rescaled", value=med[k] / tot))
    for p in range(1, 7):
        inputs.append(dict(feature="all", quantity="position_mean_fitted", position=p,
                           value=float(np.median([[r["value"] for r in inputs if r["feature"] == f and r["quantity"] == "position_mean_fitted"
                                                   and r["position"] == p][0] for f in g.FEATURES]))))
    g.write_csv(out / "followup_W0_inputs.csv", inputs)
    Cp, Y, pid, keys = person_cov(tabs, g.FEATURES, n_people)
    d = np.sqrt(np.clip(np.diag(Cp), 1e-12, None))
    Rp, psd_p = nearest_psd_corr(Cp / np.outer(d, d))
    Rw, psd_w = nearest_psd_corr(within_corr(tabs, g.FEATURES, keys, rfull))
    corr = [dict(matrix="R_person", row=i, col=j, feature_row=g.FEATURES[i], feature_col=g.FEATURES[j], value=float(Rp[i, j]))
            for i in range(16) for j in range(16)]
    corr += [dict(matrix="R_within", row=i, col=j, feature_row=g.FEATURES[i], feature_col=g.FEATURES[j], value=float(Rw[i, j]))
             for i in range(16) for j in range(16)]
    corr += [dict(matrix="R_person", row=-1, col=-1, feature_row="nearest_psd_used", feature_col="nearest_psd_used", value=psd_p),
             dict(matrix="R_within", row=-1, col=-1, feature_row="nearest_psd_used", feature_col="nearest_psd_used", value=psd_w)]
    g.write_csv(out / "followup_W0_correlations.csv", corr)
    # validation
    val = []
    pc = {(r["feature"], int(r["position"])): r for r in csv.DictReader(open(OUT / "followup_P_counts.csv")) if r["version"] == "0"}
    for f in g.FEATURES:
        T = tabs[f]
        for p in range(1, T["n_pos"] + 1):
            m = T["pos"] == p
            ppl, nst = int(np.unique(T["gp"][m]).size), int(m.sum())
            ref = pc[(f, p)]
            val.append(dict(check="counts_vs_P", feature=f, position=p, mine_people=ppl, P_people=int(ref["people"]), mine_stretches=nst,
                            P_stretches=int(ref["stretches"]), ok=bool(ppl == int(ref["people"]) and nst == int(ref["stretches"]))))
    iv = {r["feature"]: float(r["var_person"]) for r in csv.DictReader(open(OUT / "followup_I_variances.csv")) if r["person_call_term"] == "True"}
    for f in GAPLESS:
        ratio = per[f]["var_person"] / iv[f]
        val.append(dict(check="var_person_vs_I_call", feature=f, position="all_positions", mine=per[f]["var_person"], I_call=iv[f], ratio=ratio,
                        ok=bool(1 / 1.5 <= ratio <= 1.5)))
    g.write_csv(out / "followup_W0_validation.csv", val)
    names = ["time_quantiles", "sides", "complete_sides", "components_graph", "inputs", "correlations", "validation"]
    cells, bad = g.se.check_numbers_only([out / f"followup_W0_{n}.csv" for n in names])
    log(f"numbers-only check: {cells} cells, {bad} not numbers or fixed labels")
    nbad = sum(not r["ok"] for r in val)
    log(f"validation: {len(val) - nbad}/{len(val)} rows ok")
    g.add_manifest(out, dict(step="16a W0", runtime_seconds=round(time.time() - t0), versions=g.versions_info(), host=os.uname().nodename.split(".")[0],
                             code_hashes=g.code_hashes(("followup_p.py", "followup_w0.py")), label="added after the main run, after review"))
    if bad:
        sys.exit("a W0 table holds text that is not a fixed label")
    sys.exit(2 if nbad else 0)
if __name__ == "__main__":
    main()
