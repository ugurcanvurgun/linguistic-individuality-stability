"""Follow-up W3 (research plan 16e, run as 17aa): paired within-side reanalysis of stretch order. For a side s (one person-call): y_1 the first retained
stretch, L_s the mean of its stretches at positions 2 to 3 (or 2 to 6), d_s = L_s - y_1, x_s the person's other-call pattern. Model
d_s = alpha + gamma x_c + person + partner + conversation intercepts + residual (exact REML). Six variants: range (2-3, 2-6) x sample (A all eligible,
B complete, C complete with the first stretch in clock bin 0). Inference: 1,000 within-side shuffles of position order and 1,000 M2 re-draws (the W4 M2
world of P version 0), one seed per replicate shared by all variants and features (17aa point 3). Checks E1 and E2 by least squares.
Usage: STUDY1_MAIN_RUN=1 OMP_NUM_THREADS=1 python src/followup_w3.py {test|run|summarize} [--reps N] [--work DIR] [--out DIR]"""
from __future__ import annotations
import argparse, csv, multiprocessing as mp, os, sys, time
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import followup_g as g  # noqa: E402
import followup_p as fp  # noqa: E402
import followup_w2 as w2  # noqa: E402
import exp2_minutes as e2  # noqa: E402
import par  # noqa: E402
SEED0, CODE = 20270101, 103
OUT, WORK = g.OUT, ROOT / "data/derived/followup_w3"
BLOCK = 10
VARIANTS = [(rng_, smp) for rng_ in (3, 6) for smp in ("A", "B", "C")]     # index 0..5
P_C_W4 = (0.0741, 0.0497, 0.0895)   # W4 P version 0, 16-feature mean C and its M2p interval (17aa point 6)


def seed(*parts):
    return np.random.default_rng(np.random.SeedSequence([SEED0, CODE, *parts]))


class Sides:
    """Side layout of one feature of the P version 0 runner (positions 1 to 6)."""
    def __init__(self, x):
        self.x = x
        call = x.W["call"]
        self.cu, self.ci = np.unique(call, return_inverse=True)
        self.n = self.cu.size
        self.pos = x.W["bin"].astype(int)
        first = {}
        for i in range(call.size):
            c = self.ci[i]
            first.setdefault(c, i)
        rep = np.array([first[c] for c in range(self.n)])
        self.person, self.partner, self.conv = x.lp[rep], x.W["partner"][rep], x.W["conv"][rep]
        m0 = np.full(self.n, np.nan)
        z = self.pos == 0
        m0[self.ci[z]] = x.W["minute"][z]
        self.min0 = m0
        self.order_pos = np.lexsort((self.pos, call))

    def table(self, y, own):
        Y = np.full((self.n, 6), np.nan)
        Y[self.ci, self.pos] = y
        X = np.full(self.n, np.nan)
        X[self.ci] = own
        return Y, X

    def shuffled(self, y, keys):
        kf = keys[self.x.mi]
        order_key = np.lexsort((kf, self.x.W["call"]))
        ys = np.empty_like(y)
        ys[self.order_pos] = y[order_key]
        return ys


def sample_mask(S, Y, X, v):
    hi, smp = VARIANTS[v]
    rng_ = list(range(1, 3 if hi == 3 else 6))
    first = np.isfinite(Y[:, 0]) & np.isfinite(X)
    if smp == "A":
        return first & np.isfinite(Y[:, rng_]).any(1), rng_
    comp = first & np.isfinite(Y[:, rng_]).all(1)
    return (comp & (S.min0 < 3.0)) if smp == "C" else comp, rng_


def fit_variant(cr, S, Y, X, v):
    m, rng_ = sample_mask(S, Y, X, v)
    if m.sum() < 20:
        return np.nan, np.nan
    d = np.nanmean(Y[m][:, rng_], 1) - Y[m, 0]
    xc = X[m] - X[m].mean()
    try:
        f = cr.Crossed(np.column_stack([np.ones(m.sum()), xc]), [S.person[m], S.partner[m], S.conv[m]]).fit(d)
    except (TypeError, np.linalg.LinAlgError):
        return np.nan, np.nan
    if f.get("at_bound"):
        return np.nan, np.nan
    return float(f["beta"][0]), float(f["beta"][1])


class World:
    def __init__(self):
        import crossed_reml as cr
        import followup_w4 as w4
        self.cr = cr
        self.M2 = w4.M2(2)
        self.R = self.M2.R
        self.S = [Sides(x) for x in self.R.feats]

    def all_variants(self, ys, owns):
        out = np.full((len(VARIANTS), len(self.S), 2), np.nan)
        for j, S in enumerate(self.S):
            Y, X = S.table(ys[j], owns[j])
            for v in range(len(VARIANTS)):
                out[v, j] = fit_variant(self.cr, S, Y, X, v)
        return out

    def point(self):
        return self.all_variants([x.y for x in self.R.feats], [x.own for x in self.R.feats])

    def shuffle_rep(self, r):
        keys = seed(0, 1, r).random(self.R.n_master)
        return self.all_variants([S.shuffled(x.y, keys) for S, x in zip(self.S, self.R.feats)], [x.own for x in self.R.feats])

    def m2_rep(self, r):
        W = self.M2
        V = w2.generate(seed(0, 3, r), W.L, W.comp, W.phi, W.tau, 0.0, W.m, W.Rp, W.Rw, a_pos=W.a)
        vals = W.values(V)   # 17al: own patterns from all of the person's G stretches, as in the real data
        return self.all_variants([v[0] for v in vals], [v[1] for v in vals])


_C: dict = {}
def chunk_path(work, kind, r0):
    return Path(work) / f"w3_k{kind}_r{r0:04d}.npz"
def task(t):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    kind, r0, r1, work = t
    p = chunk_path(work, kind, r0)
    if p.exists():
        return str(p)
    if "w" not in _C:
        _C["w"] = World()
    W, t0 = _C["w"], time.time()
    out = [W.shuffle_rep(r) if kind == 1 else W.m2_rep(r) for r in range(r0, r1)]
    tmp = p.with_suffix(".tmp.npz"); np.savez(tmp, est=np.array(out), seconds=time.time() - t0); os.replace(tmp, p)
    return str(p)
def load(kind, n, work):
    fs = [chunk_path(work, kind, r0) for r0 in range(0, n, BLOCK)]
    if any(not f.exists() for f in fs):
        raise RuntimeError(f"W3 chunks of kind {kind} are missing")
    return np.concatenate([np.load(f)["est"] for f in fs])[:n]


# ------------------------------------------------------------------------------------------------ least-squares checks
def ols(x, y):
    X = np.column_stack([np.ones(x.size), x]); b = np.linalg.lstsq(X, y, rcond=None)[0]
    return float(b[0]), float(b[1])


def checks(W, n_boot):
    """E1 (one row per person) and E2 (8 reference stretches per side) for every variant and feature, with 1,000 person re-draws; and the validation."""
    M = g.load_master()
    rows, val = [], []
    pick8 = seed(99, 0, 0)
    for j, (S, x) in enumerate(zip(W.S, W.R.feats)):
        Y, X = S.table(x.y, x.own)
        G = g._prep(M, x.f, g.MIN_PEOPLE, g.MAX_BIN)
        gy, gcall, gper = G["y"], G["W"]["call"], G["W"]["person"]
        byp = {}
        for i in range(gy.size):
            byp.setdefault(int(gper[i]), []).append(i)
        sideper = np.array([int(x.W["person"][np.where(x.W["call"] == c)[0][0]]) for c in S.cu])
        X8 = np.full(S.n, np.nan)
        for s in range(S.n):
            rows_o = [i for i in byp.get(int(sideper[s]), []) if gcall[i] != S.cu[s]]
            if len(rows_o) >= 8:
                X8[s] = gy[pick8.choice(rows_o, 8, replace=False)].mean()
        for v in range(len(VARIANTS)):
            m, rng_ = sample_mask(S, Y, X, v)
            d = np.nanmean(Y[m][:, rng_], 1) - Y[m, 0]
            for e, xs in ((1, X[m]), (2, X8[m])):
                ok = np.isfinite(xs)
                per = S.person[m][ok]; dd, xx = d[ok], xs[ok] - xs[ok].mean()
                up = np.unique(per)
                rows_of = {q: np.where(per == q)[0] for q in up}
                if e == 1:
                    inv = np.searchsorted(up, per)
                    dp, xp = np.bincount(inv, dd) / np.bincount(inv), np.bincount(inv, xx) / np.bincount(inv)
                    est = ols(xp, dp)
                else:
                    est = ols(xx, dd)
                rb = seed(98, e, j * 10 + v)
                boot = []
                for _ in range(n_boot):
                    pk = rb.choice(up, up.size)
                    if e == 1:
                        ii = np.searchsorted(up, pk); boot.append(ols(xp[ii], dp[ii]))
                    else:
                        sel = np.concatenate([rows_of[q] for q in pk]); boot.append(ols(xx[sel], dd[sel]))
                boot = np.array(boot)
                rows.append(dict(check="E%d" % e, variant=v, range=f"2 to {VARIANTS[v][0]}", sample=VARIANTS[v][1], feature=x.f, sides=int(ok.sum()),
                                 people=int(up.size), alpha=est[0], gamma=est[1], gamma_lo=float(np.percentile(boot[:, 1], 2.5)),
                                 gamma_hi=float(np.percentile(boot[:, 1], 97.5))))
        m, rng_ = sample_mask(S, Y, X, 3)
        d = np.nanmean(Y[m][:, rng_], 1) - Y[m, 0]
        gd = ols(X[m], d)[1]; gl = ols(X[m], np.nanmean(Y[m][:, rng_], 1))[1]; gf = ols(X[m], Y[m, 0])[1]
        val.append(dict(check="ols_identity_variant_A_2_to_6", feature=x.f, gamma_ols=gd, slope_later_minus_first=gl - gf, abs_diff=abs(gd - (gl - gf)),
                        ok=bool(abs(gd - (gl - gf)) <= 1e-6)))
    return rows, val


def basic(est, draws):
    """M2b (17ab point 1): 2 x point minus the 97.5th and the 2.5th percentile of the draws."""
    lo, hi = g.pct(draws)
    return (2 * est - hi, 2 * est - lo) if np.isfinite(lo) else (np.nan, np.nan)


def mean_rows(features):
    return g.row_defs(features)


def summarize(W, pt, sh, rd, n):
    feats = W.R.features
    rows, sel = [], []
    for rt, name, idx in mean_rows(feats):
        mult = g.MULT[rt]
        A_pt, A_sh, A_rd = pt[:, idx, :].mean(1), sh[:, :, idx, :].mean(2), rd[:, :, idx, :].mean(2)
        for v in range(len(VARIANTS)):
            a, gm = A_pt[v]
            ash, gsh = A_sh[:, v, 0], A_sh[:, v, 1]
            ard, grd = A_rd[:, v, 0], A_rd[:, v, 1]
            pg = (1 + int((gsh[np.isfinite(gsh)] >= gm).sum())) / (1 + n)
            pa = (1 + int((np.abs(ash[np.isfinite(ash)]) >= abs(a)).sum())) / (1 + n)
            glo, ghi = basic(gm, grd); alo, ahi = basic(a, ard)
            rows.append(dict(row_type=rt, name=name, variant=v, range=f"2 to {VARIANTS[v][0]}", sample=VARIANTS[v][1], method="M2b",
                             alpha=float(a), alpha_lo=alo, alpha_hi=ahi, alpha_p_two_sided=pa, gamma=float(gm), gamma_lo=glo, gamma_hi=ghi,
                             gamma_p_one_sided=pg, gamma_p_corrected=min(1.0, pg * mult), redraws_valid=int(np.isfinite(grd).sum()),
                             shuffles_valid=int(np.isfinite(gsh).sum())))
        if rt == "feature":
            continue
        for hi in (3, 6):
            vB = VARIANTS.index((hi, "B"))
            for other in ("C", "A"):
                vo = VARIANTS.index((hi, other))
                dif, difb = A_pt[vo, 1] - A_pt[vB, 1], A_rd[:, vo, 1] - A_rd[:, vB, 1]
                lo, hi_ = basic(dif, difb)
                sel.append(dict(row_type=rt, name=name, range=f"2 to {hi}", contrast=f"gamma({other}) - gamma(B)", difference=float(dif), lo=lo, hi=hi_,
                                interval_contains_0=bool(lo <= 0 <= hi_)))
    return rows, sel


def counts(W):
    out = []
    for S, x in zip(W.S, W.R.feats):
        Y, X = S.table(x.y, x.own)
        for v in range(len(VARIANTS)):
            m, _ = sample_mask(S, Y, X, v)
            out.append(dict(feature=x.f, variant=v, range=f"2 to {VARIANTS[v][0]}", sample=VARIANTS[v][1], sides_total=int(S.n), sides=int(m.sum()),
                            people=int(np.unique(S.person[m]).size), sides_excluded=int(S.n - m.sum())))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["test", "run", "summarize"])
    ap.add_argument("--reps", type=int, default=1000)
    ap.add_argument("--work", default=str(WORK))
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args(argv)
    if os.environ.get("STUDY1_MAIN_RUN") != "1":
        sys.exit("set STUDY1_MAIN_RUN=1")
    work, out = Path(a.work), Path(a.out)
    work.mkdir(parents=True, exist_ok=True); out.mkdir(parents=True, exist_ok=True)
    log = lambda m: print(time.strftime("%H:%M:%S"), m, flush=True)
    if a.mode in ("test", "run"):
        tasks = [(k, r0, min(r0 + BLOCK, a.reps), str(work)) for k in (3, 1) for r0 in range(0, a.reps, BLOCK) if not chunk_path(work, k, r0).exists()]
        nw, mn = par.workers()
        log(f"W3 chunks to run: {len(tasks)} (workers {nw})")
        done, t0 = 0, time.time()
        with mp.get_context("spawn").Pool(max(1, min(nw, len(tasks)))) as pool:
            for _ in pool.imap_unordered(task, par.guarded(iter(tasks), mn), chunksize=1):
                done += 1
                if done % 10 == 0 or done == len(tasks):
                    log(f"W3 chunks: {done}/{len(tasks)} elapsed {time.time() - t0:.0f}s")
    W = World()
    pt = W.point()
    sh, rd = load(1, a.reps, work), load(3, a.reps, work)
    rows, sel = summarize(W, pt, sh, rd, a.reps)
    nb = 20 if a.mode == "test" else 1000
    e12, val = checks(W, nb)
    head = [r for r in rows if r["row_type"] == "mean_over_features" and r["variant"] == VARIANTS.index((6, "B"))][0]
    val.append(dict(check="reml_gamma_headline_vs_P_C_W4", feature="mean_over_features", gamma_ols=head["gamma"], slope_later_minus_first=P_C_W4[0],
                    abs_diff=abs(head["gamma"] - P_C_W4[0]), ok=None))
    sfx = "_test" if a.mode == "test" else ""
    g.write_csv(out / f"followup_W3_validation{sfx}.csv", val)
    bad = [v for v in val if v["ok"] is False]
    log(f"validation: {len(val) - len(bad) - 1}/{len(val) - 1} identity rows ok; headline gamma {head['gamma']:.4f} vs W4 C {P_C_W4[0]:.4f}")
    if bad:
        sys.exit("W3 validation failed (16e): nothing else is written")
    g.write_csv(out / f"followup_W3_series{sfx}.csv", rows)
    g.write_csv(out / f"followup_W3_selection{sfx}.csv", sel)
    g.write_csv(out / f"followup_W3_checks_E1_E2{sfx}.csv", e12)
    g.write_csv(out / f"followup_W3_counts{sfx}.csv", counts(W))
    for r in rows:
        if r["row_type"] == "mean_over_features":
            log(f"v{r['variant']} {r['range']} {r['sample']}: alpha {r['alpha']:.4f} [{r['alpha_lo']:.4f}, {r['alpha_hi']:.4f}] gamma {r['gamma']:.4f} "
                f"[{r['gamma_lo']:.4f}, {r['gamma_hi']:.4f}] p {r['gamma_p_one_sided']:.4f}")


if __name__ == "__main__":
    main()
