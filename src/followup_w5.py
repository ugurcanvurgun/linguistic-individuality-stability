"""Follow-up W5 (research plan 16j, run as 17aj): (a) variance components at their boundary by clock bin and position; (b) marginal least-squares slopes
for four features against the crossed model; (c) one target call per person with a dyadic cluster-robust variance (Aronow, Samii and Assenova 2015).
Usage: STUDY1_MAIN_RUN=1 OMP_NUM_THREADS=1 python src/followup_w5.py"""
from __future__ import annotations
import csv, os, sys, time
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import followup_g as g  # noqa: E402
import followup_p as fp  # noqa: E402
import followup_w4 as w4  # noqa: E402
SEED0, CODE = 20270101, 105
OUT = g.OUT
MARGINAL = ("speech_rate", "filler_rate", "pronoun_rate", "log_word_freq")
N_BOOT, N_TARGET = 1000, 200


def rng_for(*p):
    return np.random.default_rng(np.random.SeedSequence([SEED0, CODE, *p]))


def members(x, M):
    """Speaker and partner identity of every row (global person number; partners outside the cohort get their own codes)."""
    P = g._prep(M, x.f, g.MIN_PEOPLE, g.MAX_BIN)
    W = P["W"]
    mp = np.full(int(W["partner"].max()) + 1, -1)
    mp[W["person"]] = P["gp"]
    sel_mi = {int(m): i for i, m in enumerate(P["mi"])}
    idx = np.array([sel_mi[int(m)] for m in x.mi])
    part, pin = W["partner"][idx], W["partner_in"][idx]
    off = int(M["_pid"].max()) + 1
    return P["gp"][idx], np.where(pin, mp[np.where(pin, part, 0)], off + part)


def dyadic_sandwich(X, e, spk, prt, Winv=None):
    """Proposition 1 of Aronow et al. (2015): (X'X)^-1 sum over pairs sharing a member of X_d X_d' e_d e_d' (X'X)^-1; with Winv (the inverse fitted
    covariance) the same sandwich with GLS weights (17aj point 4; not in the paper). Returns the covariance matrix."""
    ids = np.concatenate([spk, prt]); u, inv = np.unique(ids, return_inverse=True)
    n = X.shape[0]
    A = np.zeros((n, u.size)); A[np.arange(n), inv[:n]] = 1; A[np.arange(n), inv[n:]] = 1
    S = (A @ A.T) > 0
    Xw = X if Winv is None else Winv @ X
    B = np.linalg.inv(X.T @ Xw)
    a = Xw * e[:, None]
    meat = a.T @ (S.astype(float) @ a)
    return B @ meat @ B


def gls_winv(f, Z_list, n):
    V = f["sigma2"] * np.eye(n)
    for v, Z in zip(f["var"], Z_list):
        V += v * (Z @ Z.T)
    return np.linalg.inv(V)


def indicator(codes):
    u, inv = np.unique(codes, return_inverse=True)
    Z = np.zeros((codes.size, u.size)); Z[np.arange(codes.size), inv] = 1
    return Z


def part_a(R, label, ref_series):
    rows, val = [], []
    for x in R.feats:
        for b, r in enumerate(x.rows):
            f = x.designs[b].fit(x.y[r])
            tot = f["sigma2"] + float(np.sum(f["var"]))
            comp = dict(person=f["var"][0], partner=f["var"][1], conversation=f["var"][2], residual=f["sigma2"])
            rows.append(dict(time=label, feature=x.f, cell=b, stretches=int(r.size), slope=float(f["beta"][1]),
                             **{f"var_{k}": float(v) for k, v in comp.items()},
                             **{f"{k}_at_boundary": bool(v <= 1e-8 * tot) for k, v in comp.items() if k != "residual"},
                             corr_baseline_value=float(np.corrcoef(x.own[r], x.y[r])[0, 1])))
            d = float(f["beta"][1] - ref_series[(x.f, b)])
            val.append(dict(time=label, feature=x.f, cell=b, diff=d, ok=bool(abs(d) <= 1e-6)))
    return rows, val


def ols_cluster(x, y, person, w=None):
    X = np.column_stack([np.ones(x.size), x]); w = np.ones(x.size) if w is None else w
    XtX = X.T @ (X * w[:, None]); b = np.linalg.solve(XtX, X.T @ (w * y))
    return b


def part_b(R, label, M):
    """Per feature of MARGINAL: OLS slope per cell, person-clustered SE, and 1,000 person re-draws (weights)."""
    out = []
    n = R.n
    for x in R.feats:
        if x.f not in MARGINAL:
            continue
        pt = np.array([ols_cluster(x.own[r], x.y[r], x.lp[r])[1] for r in x.rows])
        se = []
        for r in x.rows:
            X = np.column_stack([np.ones(r.size), x.own[r]]); e = x.y[r] - X @ ols_cluster(x.own[r], x.y[r], x.lp[r])
            B = np.linalg.inv(X.T @ X); u, inv = np.unique(x.lp[r], return_inverse=True)
            G = np.zeros((u.size, 2)); np.add.at(G, inv, X * e[:, None])
            se.append(float(np.sqrt((B @ (G.T @ G) @ B)[1, 1])))
        bt = []
        for k in range(N_BOOT):
            pick = rng_for(1, 2, k).integers(0, n, n); w = np.bincount(pick, minlength=n).astype(float)
            bt.append([ols_cluster(x.own[r], x.y[r], x.lp[r], w[x.lp[r]])[1] for r in x.rows])
        bt = np.array(bt)
        f_, l_ = pt[0], pt[1:].mean(); fb, lb = bt[:, 0], bt[:, 1:].mean(1)
        out.append(dict(time=label, feature=x.f, first=float(f_), first_lo=g.pct(fb)[0], first_hi=g.pct(fb)[1], later=float(l_), later_lo=g.pct(lb)[0],
                        later_hi=g.pct(lb)[1], C=float(l_ - f_), C_lo=g.pct(lb - fb)[0], C_hi=g.pct(lb - fb)[1], ratio=float(f_ / l_),
                        ratio_lo=g.pct(fb / lb)[0], ratio_hi=g.pct(fb / lb)[1], se_first_cluster_person=se[0]))
    return out


def crossed_intervals(s, feats):
    D = w4.load(s, 1000, w4.WORK)["beta"]
    rc = {(r["name"]): r for r in csv.DictReader(open(OUT / "followup_W4_ratio_contrast.csv")) if r["series"] == "%s%d" % w4.SERIES[s] and r["row_type"] == "feature"}
    out = {}
    for j, f in enumerate(feats):
        fb, lb = D[:, j, 0], D[:, j, 1:].mean(1)
        o = rc[f]
        out[f] = dict(first=float(o["beta_first"]), first_lo=g.pct(fb)[0], first_hi=g.pct(fb)[1], later=float(o["later_level"]), later_lo=g.pct(lb)[0],
                      later_hi=g.pct(lb)[1], C=float(o["contrast_C"]), C_lo=float(o["C_lo"]), C_hi=float(o["C_hi"]))
    mean = dict(first=np.mean([D[:, j, 0] for j in range(len(feats))], 0), later=np.mean([D[:, j, 1:].mean(1) for j in range(len(feats))], 0))
    return out, mean, D


def part_c(R, label, M, mean_draws):
    """200 target-call draws: REML (partner, conversation) per feature and cell; OLS and GLS-weighted dyadic sandwich SE; the 16-feature quantities."""
    import crossed_reml as cr
    conv_all = M["conv"].to_numpy(); pid_all = M["_pid"].to_numpy()
    calls = {}
    for p, c in zip(pid_all, conv_all):
        calls.setdefault(int(p), set()).add(c)
    people = sorted(p for p, cs in calls.items() if len(cs) >= 2)
    mem = [members(x, M) for x in R.feats]
    slopes = np.full((N_TARGET, len(R.feats), R.B), np.nan)
    se_rows = []
    check = None
    for k in range(N_TARGET):
        rng = rng_for(2, 2, k)
        target = {p: sorted(calls[p])[rng.integers(0, len(calls[p]))] for p in people}
        for j, x in enumerate(R.feats):
            cv = conv_all[x.mi]; gp = pid_all[x.mi]
            is_t = np.array([target.get(int(p)) == c for p, c in zip(gp, cv)])
            spk, prt = mem[j]
            for b, r in enumerate(x.rows):
                rr = r[is_t[r]]
                if rr.size < 30:
                    continue
                X = np.column_stack([np.ones(rr.size), x.own[rr]])
                facs = [x.W["partner"][rr], x.W["conv"][rr]]
                try:
                    f = cr.Crossed(X, facs).fit(x.y[rr])
                except (TypeError, np.linalg.LinAlgError):
                    continue
                slopes[k, j, b] = f["beta"][1]
                if k == 0:     # the dyadic standard errors of a typical draw (draw 0)
                    e_ols = x.y[rr] - X @ np.linalg.lstsq(X, x.y[rr], rcond=None)[0]
                    V_ols = dyadic_sandwich(X, e_ols, spk[rr], prt[rr])
                    Winv = gls_winv(f, [indicator(z) for z in facs], rr.size)
                    e_gls = x.y[rr] - X @ f["beta"]
                    V_gls = dyadic_sandwich(X, e_gls, spk[rr], prt[rr], Winv)
                    se_rows.append(dict(time=label, feature=x.f, cell=b, rows=int(rr.size), slope_reml=float(f["beta"][1]), se_reml_model=float(f["se"][1]),
                                        se_dyadic_ols=float(np.sqrt(V_ols[1, 1])), se_dyadic_gls_weighted=float(np.sqrt(V_gls[1, 1]))))
                    if check is None:   # with W = I the GLS form must equal the paper's estimator
                        check = float(np.abs(dyadic_sandwich(X, e_ols, spk[rr], prt[rr], np.eye(rr.size)) - V_ols).max())
    m = np.nanmean(slopes, 0)                                               # (features, cells): mean over draws
    s = np.nanstd(slopes, 0, ddof=1)
    F16 = slopes.mean(1)                                                    # per draw, 16-feature mean per cell
    first, later = F16[:, 0], F16[:, 1:].mean(1)
    summ = dict(time=label, first_mean=float(np.nanmean(first)), first_sd_over_draws=float(np.nanstd(first, ddof=1)), later_mean=float(np.nanmean(later)),
                later_sd_over_draws=float(np.nanstd(later, ddof=1)), C_mean=float(np.nanmean(later - first)), C_sd_over_draws=float(np.nanstd(later - first, ddof=1)),
                ratio_mean=float(np.nanmean(first / later)), draws=N_TARGET)
    per = [dict(time=label, feature=x.f, cell=b, mean_slope_over_draws=float(m[j, b]), sd_over_draws=float(s[j, b])) for j, x in enumerate(R.feats) for b in range(R.B)]
    return summ, per, se_rows, check


def main():
    if os.environ.get("STUDY1_MAIN_RUN") != "1":
        sys.exit("set STUDY1_MAIN_RUN=1")
    log = lambda m: print(time.strftime("%H:%M:%S"), m, flush=True)
    M = g.load_master(g.MAIN_TABLE)
    RG, RP = g.get_runner(g.make_spec(0, g.FEATURES)), None
    refG = {(r["name"], int(r["bin"])): float(r["coefficient"]) for r in csv.DictReader(open(OUT / "followup_G_series.csv"))
            if r["version"] == "0" and r["row_type"] == "feature" and r["curve"] == "self_match"}
    refP = {(r["name"], int(r["position"]) - 1): float(r["coefficient"]) for r in csv.DictReader(open(OUT / "followup_P_series.csv"))
            if r["version"] == "0" and r["row_type"] == "feature" and r["curve"] == "self_match"}
    A, V, Bm, Cs, Cp, Cse, chk = [], [], [], [], [], [], []
    for label, s, get, ref in (("clock_bins", 0, lambda: g.get_runner(g.make_spec(0, g.FEATURES)), refG), ("stretch_order", 2, lambda: fp.get_runner(fp.make_spec(0)), refP)):
        R = get()
        a, v = part_a(R, label, ref); A += a; V += v
        log(f"{label}: (a) {sum(x['ok'] for x in v)}/{len(v)} point slopes reproduced")
        crossed, mean_d, D = crossed_intervals(s, R.features)
        for row in part_b(R, label, M):
            c = crossed[row["feature"]]
            agree = all(c[k + "_lo"] <= row[k] <= c[k + "_hi"] for k in ("first", "later", "C"))
            Bm.append(dict(row, **{f"crossed_{k}": v_ for k, v_ in c.items()}, agree=agree))
        log(f"{label}: (b) done")
        summ, per, ser, ck = part_c(R, label, M, mean_d)
        rc = [r for r in csv.DictReader(open(OUT / "followup_W4_ratio_contrast.csv")) if r["series"] == "%s%d" % w4.SERIES[s] and r["row_type"] == "mean_over_features"][0]
        fl, fh = g.pct(mean_d["first"]); ll, lh = g.pct(mean_d["later"])
        summ.update(main_first=float(rc["beta_first"]), main_first_lo=fl, main_first_hi=fh, main_later=float(rc["later_level"]), main_later_lo=ll, main_later_hi=lh,
                    main_C_lo=float(rc["C_lo"]), main_C_hi=float(rc["C_hi"]), main_ratio_lo=float(rc["ratio_lo"]), main_ratio_hi=float(rc["ratio_hi"]))
        summ["agree"] = bool(fl <= summ["first_mean"] <= fh and ll <= summ["later_mean"] <= lh and summ["main_C_lo"] <= summ["C_mean"] <= summ["main_C_hi"]
                             and summ["main_ratio_lo"] <= summ["ratio_mean"] <= summ["main_ratio_hi"])
        Cs.append(summ); Cp += per; Cse += ser; chk.append(dict(time=label, check="gls_form_with_identity_equals_paper_estimator", max_abs_diff=ck, ok=bool(ck is not None and ck <= 1e-10)))
        log(f"{label}: (c) {summ}")
    V += chk
    g.write_csv(OUT / "followup_W5_validation.csv", V)
    if not all(v["ok"] for v in V):
        sys.exit("W5 validation failed (16j): nothing else is written")
    bnd = []
    for label in ("clock_bins", "stretch_order"):
        for f in g.FEATURES:
            rr = [a for a in A if a["time"] == label and a["feature"] == f]
            bnd.append(dict(time=label, feature=f, cells=len(rr), **{f"share_{k}_at_boundary": float(np.mean([a[f"{k}_at_boundary"] for a in rr])) for k in ("person", "partner", "conversation")}))
    for rows, name in ((A, "boundary_cells"), (bnd, "boundary_shares"), (Bm, "marginal"), (Cs, "target_call_summary"), (Cp, "target_call_by_cell"), (Cse, "target_call_dyadic_se")):
        g.write_csv(OUT / f"followup_W5_{name}.csv", rows)
    log("tables written")


if __name__ == "__main__":
    main()
