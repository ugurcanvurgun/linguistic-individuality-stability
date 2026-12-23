"""Follow-up W7 (research plan 16i, run as 17ai): the held-out prediction check of 15b with both squared errors, scaling inside the training folds and a
partner check. Least squares; 10 person-level folds; point fit, 1,000 shuffles, 1,000 person re-draws (as 15b).
Scaling (16i a): per fold, the mean and SD of the feature over the training folds (all bins) scale training and test values and the own pattern. Ordinary least
squares with an intercept is equivariant under one affine change of x and y, so the fold's SSE in scaled units is its raw SSE divided by that fold's SD squared;
the gain pools the scaled SSE over folds. PL1: the held-out stretches whose partner is not in the cohort or is in the same fold. PL2 is not run (W0-4: the
largest connected component holds 89% of the people, above 25%).
Usage: STUDY1_MAIN_RUN=1 OMP_NUM_THREADS=1 python src/followup_w7.py"""
from __future__ import annotations
import csv, os, sys, time
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import followup_g as g  # noqa: E402
import followup_q as q  # noqa: E402
SEED0, CODE, K = 20270101, 107, q.K_FOLDS
OUT = g.OUT


def fold_sse(x, y, w, fold, test_mask=None):
    """Per fold (SSE0, SSE1, n) of y ~ 1 and y ~ 1 + x fitted on the other folds; test rows restricted by test_mask."""
    s = lambda v: np.bincount(fold, v, K)
    n_, sx, sy, sxx, sxy = s(w), s(w * x), s(w * y), s(w * x * x), s(w * x * y)
    tn, tx, ty, txx, txy = (a.sum() - a for a in (n_, sx, sy, sxx, sxy))
    with np.errstate(invalid="ignore", divide="ignore"):
        b = (txy - tx * ty / tn) / (txx - tx * tx / tn)
        a = (ty - b * tx) / tn
        a0 = ty / tn
    if not (np.all(tn >= 3) and np.all(txx - tx * tx / tn > 1e-12)):
        return None
    tm = np.ones(x.size, bool) if test_mask is None else test_mask
    e1 = (y - a[fold] - b[fold] * x) ** 2 * w * tm
    e0 = (y - a0[fold]) ** 2 * w * tm
    return np.bincount(fold, e0, K), np.bincount(fold, e1, K), np.bincount(fold, w * tm, K)


class Feat:
    def __init__(self, Q, M):
        self.Q = Q
        P = g._prep(M, Q.f, g.MIN_PEOPLE, g.MAX_BIN)
        sel = P["ok"]; W = P["W"]
        wp = W["person"][sel]; gp = P["gp"][sel]
        mp = np.full(int(W["partner"].max()) + 1, -1)
        mp[wp] = gp                                                    # feature-table person code -> global person number
        part = W["partner"][sel]; pin = W["partner_in"][sel]
        self.partner_gp = np.where(pin, mp[np.where(pin, part, 0)], -1)

    def evaluate(self, fold_of_person, w_of_person=None, y=None, scaled=True):
        Q = self.Q
        y = Q.y if y is None else y
        fold = fold_of_person[Q.lp]
        w = np.ones(y.size) if w_of_person is None else w_of_person[Q.lp]
        sd = np.empty(K)
        for f in range(K):
            tr = (fold != f) & (w > 0)
            m = np.average(y[tr], weights=w[tr]); sd[f] = np.sqrt(np.average((y[tr] - m) ** 2, weights=w[tr]))
        sc = 1.0 / sd ** 2 if scaled else np.ones(K)
        pf = np.where(self.partner_gp >= 0, fold_of_person[np.maximum(self.partner_gp, 0)], -1)
        pl1 = (self.partner_gp < 0) | (pf == fold)
        out = np.full((Q.B, 5), np.nan)   # gain, MSE0, MSE1, gain PL1, share of held-out stretches with a cohort partner in training
        for b, r in enumerate(Q.rows):
            A = fold_sse(Q.x[r], y[r], w[r], fold[r])
            B = fold_sse(Q.x[r], y[r], w[r], fold[r], pl1[r])
            if A is None:
                continue
            s0, s1, n = (v * sc if i < 2 else v for i, v in enumerate(A))
            t0, t1, _ = (v * sc if i < 2 else v for i, v in enumerate(B))
            out[b] = [1 - s1.sum() / s0.sum(), s0.sum() / n.sum(), s1.sum() / n.sum(), 1 - t1.sum() / t0.sum(),
                      float(np.average(~pl1[r], weights=w[r]))]
        return out


def replicates(F, n_master, n, code, scaled, log):
    def one(kind, r):
        rng = np.random.default_rng(np.random.SeedSequence([SEED0, code, kind, r]))
        keys = pick = None
        if kind == 1:
            keys = rng.random(n_master)
        if kind == 2:
            pick = rng.integers(0, n, n)
        fold = q.fold_assign(rng, n)
        w = None if pick is None else np.bincount(pick, minlength=n).astype(float)
        return np.array([x.evaluate(fold, w, x.Q.shuffled_y(keys) if kind == 1 else None, scaled) for x in F])
    pt = np.array([x.evaluate(q.fold_assign(np.random.default_rng(np.random.SeedSequence([SEED0, code, 0, 0])), n), None, None, scaled) for x in F])
    t0 = time.time()
    sh = np.array([one(1, r) for r in range(1000)]); log(f"code {code} scaled {scaled}: shuffles {time.time() - t0:.0f}s")
    rd = np.array([one(2, r) for r in range(1000)]); log(f"code {code} scaled {scaled}: re-draws {time.time() - t0:.0f}s")
    return pt, sh, rd


def mse_rows(features, pt, rd):
    rows = []
    for rt, name, idx in g.row_defs(features):
        for k, nm in ((1, "MSE_0"), (2, "MSE_1")):
            P, B = pt[..., k][idx].mean(0), rd[..., k][:, idx].mean(1)   # take the error first: mixed advanced indexing would move axes
            for b in range(P.size):
                lo, hi = g.pct(B[:, b])
                rows.append(dict(row_type=rt, name=name, error=nm, bin=b, value=float(P[b]), lo=lo, hi=hi))
            d, db = P[0] - P[1:].mean(), B[:, 0] - B[:, 1:].mean(1)
            lo, hi = g.pct(db)
            rows.append(dict(row_type=rt, name=name, error=nm, bin="bin0_minus_later", value=float(d), lo=lo, hi=hi, interval_excludes_0=bool(lo > 0 or hi < 0)))
    return rows


def main():
    if os.environ.get("STUDY1_MAIN_RUN") != "1":
        sys.exit("set STUDY1_MAIN_RUN=1")
    log = lambda m: print(time.strftime("%H:%M:%S"), m, flush=True)
    M = g.load_master(g.MAIN_TABLE)
    QR = q.QRunner(M)
    F = [Feat(x, M) for x in QR.feats]
    # validation 1: all-stretch scaling under the 15b seeds reproduces Q
    pt0, sh0, rd0 = replicates(F, QR.n_master, QR.n, q.CODE_Q, False, log)
    ser, con = q.row_stats(QR.features, pt0[..., 0], sh0[..., 0], rd0[..., 0], 1000)
    Qs = {(r["row_type"], r["name"], r["curve"], int(r["bin"])): r for r in csv.DictReader(open(OUT / "followup_Q_gain_by_bin.csv"))}
    Qc = {(r["row_type"], r["name"]): r for r in csv.DictReader(open(OUT / "followup_Q_gain_contrast.csv"))}
    val = []
    for r in ser:
        if r["curve"] != "held_out_gain":
            continue
        o = Qs[(r["row_type"], r["name"], r["curve"], r["bin"])]
        d = r["gain"] - float(o["gain"]); wdt = float(o["hi"]) - float(o["lo"])
        val.append(dict(check="Q_point_gain", row=f"{r['row_type']}:{r['name']}:{r['bin']}", diff=d, ok=bool(abs(d) <= 1e-6)))
        for k in ("lo", "hi"):
            dd = r[k] - float(o[k]); val.append(dict(check=f"Q_{k}", row=f"{r['row_type']}:{r['name']}:{r['bin']}", diff=dd, ok=bool(abs(dd) <= 0.10 * wdt)))
    for r in con:
        o = Qc[(r["row_type"], r["name"])]
        d = r["contrast_C"] - float(o["contrast_C"]); val.append(dict(check="Q_point_C", row=f"{r['row_type']}:{r['name']}", diff=d, ok=bool(abs(d) <= 1e-6)))
    g.write_csv(OUT / "followup_W7_validation.csv", val)
    bad = [v for v in val if not v["ok"]]
    log(f"validation {len(val) - len(bad)}/{len(val)} ok")
    if bad:
        sys.exit("W7 validation failed (16i): nothing else is written")
    pt, sh, rd = replicates(F, QR.n_master, QR.n, CODE, True, log)
    ser, con = q.row_stats(QR.features, pt[..., 0], sh[..., 0], rd[..., 0], 1000)
    ser1, con1 = q.row_stats(QR.features, pt[..., 3], sh[..., 3], rd[..., 3], 1000)
    g.write_csv(OUT / "followup_W7_gain_by_bin.csv", [dict(version="training_fold_scaling", **r) for r in ser] + [dict(version="PL1", **r) for r in ser1])
    g.write_csv(OUT / "followup_W7_gain_contrast.csv", [dict(version="training_fold_scaling", **r) for r in con] + [dict(version="PL1", **r) for r in con1])
    g.write_csv(OUT / "followup_W7_mse_by_bin.csv", mse_rows(QR.features, pt, rd))
    share = [dict(feature=f, bin=b, share_held_out_with_cohort_partner_in_training=float(pt[i, b, 4])) for i, f in enumerate(QR.features) for b in range(QR.B)]
    g.write_csv(OUT / "followup_W7_partner_check.csv", share + [dict(feature="PL2", bin="", share_held_out_with_cohort_partner_in_training=np.nan,
                                                                    note="not run: the largest connected component holds 89% of the people (W0-4), above 25%")])
    g.write_csv(OUT / "followup_W7_counts.csv", [dict(feature=f, bin=b, people=x.people_bin[b], stretches=x.stretches_bin[b]) for f, x in zip(QR.features, QR.feats) for b in range(QR.B)])
    for c, lab in ((con, "scaled"), (con1, "PL1")):
        r = [x for x in c if x["row_type"] == "mean_over_features"][0]
        log(f"{lab}: gain first {r['gain_first']:.4f} later {r['later_level']:.4f} ratio {r['ratio']:.4f} [{r['ratio_lo']:.4f}, {r['ratio_hi']:.4f}] C {r['contrast_C']:.4f} [{r['C_lo']:.4f}, {r['C_hi']:.4f}]")


if __name__ == "__main__":
    main()
