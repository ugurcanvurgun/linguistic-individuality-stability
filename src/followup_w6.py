"""Follow-up W6 (research plan 16g, run as 17ag): direct test of the function-word contrast (H2) in each joint draw, the stretch-order counterparts of the
15c summaries and heterogeneity, and the coverage of the 15c heterogeneity interval. No model fit: W4 M2 draws (G version 0, P version 0), stored shuffles.
Usage: STUDY1_MAIN_RUN=1 python src/followup_w6.py"""
from __future__ import annotations
import csv, os, sys, time
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import followup_g as g  # noqa: E402
import followup_r as fr  # noqa: E402
import followup_w4 as w4  # noqa: E402
OUT = g.OUT
FW_SETS = {"all_8": None, "without_pronoun_rate": ("pronoun_rate",), "without_pronoun_rate_and_you_rate": ("pronoun_rate", "you_rate")}
OTHER_FAMS = ("speech_rate", "disfluency", "interaction")
OTHER_FEATS = ("speech_rate", "filler_rate", "um_ratio", "assent_rate")
TAU2 = (0.0, 0.0005, 0.001, 0.0018, 0.004)


def arrays(s):
    """point [nf, B], shuffles [R, nf, B], M2 draws [R, nf, B] of one W4 series."""
    R = w4.runner_of(s)
    sh = g.load_reps(w4.spec_of(s), 1, 1000, w4.stored_work(s))[0]
    rd = w4.load(s, 1000, w4.WORK)["beta"]
    return R.features, R.point()[0], sh, rd


def Cf(b):
    return b[..., 1:].mean(-1) - b[..., 0]


def validation(label, feats, pt, sh, rd):
    W = {(r["row_type"], r["name"]): r for r in csv.DictReader(open(OUT / "followup_W4_ratio_contrast.csv")) if r["series"] == label}
    rows = []
    for rt, name, idx in g.row_defs(feats):
        if rt == "feature":
            continue
        P_b, S_b, B_b = pt[idx].mean(0), sh[:, idx].mean(1), rd[:, idx].mean(1)
        C_p, C_s, C_b = Cf(P_b), Cf(S_b), Cf(B_b)
        mine = dict(contrast_C=float(C_p), C_lo=g.pct(C_b)[0], C_hi=g.pct(C_b)[1], C_p_shuffle=g.p_up(C_s, C_p, sh.shape[0]))
        for k, v in mine.items():
            d = v - float(W[(rt, name)][k])
            rows.append(dict(series=label, row_type=rt, name=name, item=k, diff=d, ok=bool(abs(d) <= 1e-6)))
    return rows


def contrast_rows(label, feats, pt, sh, rd):
    """H2a and H2b for the three function-word sets: D per draw, percentile interval, share above 0, one-sided shuffle p."""
    cp, cs, cb = Cf(pt), Cf(sh), Cf(rd)
    fam = np.array([g.FAM_OF[f] for f in feats])
    rows = []
    for setname, drop in FW_SETS.items():
        fw = np.array([g.FAM_OF[f] == "function_words" and (drop is None or f not in drop) for f in feats])
        for weighting in ("H2a_family", "H2b_feature"):
            if weighting == "H2a_family":
                other = lambda c: np.mean([c[..., fam == F].mean(-1) for F in OTHER_FAMS], axis=0)
            else:
                oi = np.array([f in OTHER_FEATS for f in feats])
                other = lambda c, oi=oi: c[..., oi].mean(-1)
            D = lambda c: c[..., fw].mean(-1) - other(c)
            Dp, Ds, Db = D(cp), D(cs), D(cb)
            lo, hi = g.pct(Db)
            rows.append(dict(time=label, weighting=weighting, function_word_set=setname, n_function_words=int(fw.sum()), D=float(Dp), D_lo=lo, D_hi=hi,
                             share_draws_above_0=float(np.mean(Db[np.isfinite(Db)] > 0)), p_shuffle=g.p_up(Ds, Dp, sh.shape[0]),
                             headline=bool(weighting == "H2a_family" and setname == "all_8"), method="M2p"))
    return rows


def h2_decision(rows, label):
    h = [r for r in rows if r["time"] == label and r["headline"]][0]
    nop = [r for r in rows if r["time"] == label and r["weighting"] == "H2a_family" and r["function_word_set"] == "without_pronoun_rate_and_you_rate"][0]
    passes = h["D_lo"] > 0 and h["p_shuffle"] <= 0.05
    if passes and nop["D_lo"] > 0:
        w = "function-word measures change more than pace, filler and assent measures"
    elif passes:
        w = "the contrast depends on the overlapping pronoun measures"
    else:
        w = "the contrast is not shown"
    return dict(time=label, rule="H2", headline_passes=passes, without_pronouns_lo_above_0=bool(nop["D_lo"] > 0), wording=w)


def coverage(feats, rd_g, pt_g, n_sets=1000, n_pseudo=1000):
    Cb = Cf(rd_g); Cb = Cb[np.isfinite(Cb).all(1)]
    Sigma = np.cov(Cb, rowvar=False)
    s2 = np.diag(Sigma)
    cp = Cf(pt_g)
    c = float((cp / s2).sum() / (1 / s2).sum())
    Lc = np.linalg.cholesky(Sigma)
    rows = []
    for ti, t2 in enumerate(TAU2):
        cov_hit, rej, n = 0, 0, 0
        for k in range(n_sets):
            rng = np.random.default_rng(np.random.SeedSequence([20270101, 106, ti, k, 0]))
            Cstar = c + rng.normal(0, np.sqrt(t2), 16) + Lc @ rng.standard_normal(16)
            pseudo = Cstar + rng.standard_normal((n_pseudo, 16)) @ Lc.T
            h = fr.heterogeneity(Cstar, pseudo)
            cov_hit += int(h["tau2_lo"] <= t2 <= h["tau2_hi"]); rej += int(h["Q_p"] <= 0.05); n += 1
        rows.append(dict(tau2_true=t2, sets=n, pseudo_redraws=n_pseudo, tau2_interval_coverage=cov_hit / n, Q_rejection_rate=rej / n))
    return rows


def main():
    if os.environ.get("STUDY1_MAIN_RUN") != "1":
        sys.exit("set STUDY1_MAIN_RUN=1")
    log = lambda m: print(time.strftime("%H:%M:%S"), m, flush=True)
    data = {"G0": arrays(0), "P0": arrays(2)}
    val = []
    for lab, (feats, pt, sh, rd) in data.items():
        val += validation(lab, feats, pt, sh, rd)
    g.write_csv(OUT / "followup_W6_validation.csv", val)
    bad = [v for v in val if not v["ok"]]
    log(f"validation {len(val) - len(bad)}/{len(val)} ok")
    if bad:
        sys.exit("W6 validation failed (17ag point 3)")
    cr, dec, summ, het = [], [], [], []
    for lab, (feats, pt, sh, rd) in data.items():
        cr += contrast_rows(lab, feats, pt, sh, rd)
        dec.append(h2_decision(cr, lab))
        summ += [dict(time=lab, method="M2p", **r) for r in fr.summary_rows(0, feats, pt, sh, rd, sh.shape[0])]
        het += [dict(time=lab, method="M2p", **r) for r in fr.heterogeneity_rows(0, feats, pt, rd)]
    g.write_csv(OUT / "followup_W6_family_contrast.csv", cr)
    g.write_csv(OUT / "followup_W6_decision.csv", dec)
    g.write_csv(OUT / "followup_W6_stretch_summaries.csv", summ)
    g.write_csv(OUT / "followup_W6_stretch_heterogeneity.csv", het)
    feats, pt, sh, rd = data["G0"]
    cov = coverage(feats, rd, pt)
    g.write_csv(OUT / "followup_W6_heterogeneity_coverage.csv", cov)
    for r in cr:
        log(f"{r['time']} {r['weighting']} {r['function_word_set']}: D {r['D']:.4f} [{r['D_lo']:.4f}, {r['D_hi']:.4f}] p {r['p_shuffle']:.4f}")
    for d in dec:
        log(d)
    for r in cov:
        log(r)


if __name__ == "__main__":
    main()
