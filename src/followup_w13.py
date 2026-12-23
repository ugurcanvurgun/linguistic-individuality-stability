"""Follow-up W13 (research plan 17a, run as 17ao): within-conversation first-window prediction. For one side (one person in one call), how much of the
across-side variation of the side's later feature mean does one 250-word window predict? A regression gain on feature values; it identifies nobody.

Rows per feature (same eligible sides): main (predictor position 1, target positions 2+), p1, p2, p3 (predictor position 1, 2 or 3, target positions 4+).
Models: A0 intercept; A1 + predictor; A4 + other-calls pattern x; A5 + x + predictor. Gain = 1 - SSE(model) / SSE(A0), pooled over 10 person folds.
Partner rule: a training side is dropped from fold k when its conversation has a side in fold k.

Seeds   SeedSequence([20270101, 113, kind, r]); kind 0 point (folds from r = 0), 1 shuffle, 2 re-draw; first draw keys or people, second the folds.
        Planted run: SeedSequence([20270101, 113, 50 + g, dataset, 0]); first the generator values, then the folds.
Usage   STUDY1_MAIN_RUN=1 OMP_NUM_THREADS=1 .venv/bin/python src/followup_w13.py {validate|run|planted|summarize}"""
import argparse, csv, os, sys, time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import exp2_minutes as e2  # noqa: E402
import followup_g as g  # noqa: E402

SEED0, CODE = g.SEED0, 113
K = 10
OUT = g.OUT
WORK = ROOT / "data/derived/followup_w13"
ROWS = ["main", "p1", "p2", "p3"]
MODELS = ["A1", "A4", "A5"]
PRED_POS = {"main": 1, "p1": 1, "p2": 2, "p3": 3}
TARGET_FROM = {"main": 2, "p1": 4, "p2": 4, "p3": 4}


def rng_of(*k):
    return np.random.default_rng(np.random.SeedSequence([SEED0, CODE, *k]))


def fold_assign(rng, n):
    fold = np.empty(n, int)
    fold[rng.permutation(n)] = np.arange(n) % K
    return fold


# ------------------------------------------------------------------------------------------------ gain with fold-specific training sets
def pooled_gains(T, preds, w, fold, conv, partner_rule=True, check=True):
    """Held-out gains of the models in `preds` (dict name -> design columns without intercept) over the intercept-only model, pooled over folds.
    Returns (dict name -> gain, removed counts per fold). Rows with weight 0 are absent."""
    keep = w > 0
    T, w, fold, conv = T[keep], w[keep], fold[keep], conv[keep]
    preds = {m: X[keep] for m, X in preds.items()}
    sse = {m: 0.0 for m in preds}
    sse0, removed = 0.0, np.zeros(K, int)
    nconv = int(conv.max()) + 1 if conv.size else 0
    for k in range(K):
        te = fold == k
        if not te.any():
            continue
        tr = ~te
        if partner_rule:
            bad = np.zeros(nconv, bool)
            bad[conv[te]] = True
            drop = tr & bad[conv]
            removed[k] = int(drop.sum())
            tr = tr & ~drop
            if check and bad[conv[tr]].any():
                raise AssertionError("a test conversation is in the training set")
        wt = w[tr]
        if wt.sum() < 3:
            return {m: np.nan for m in preds}, removed
        mu = (wt * T[tr]).sum() / wt.sum()
        sse0 += float((w[te] * (T[te] - mu) ** 2).sum())
        for m, X in preds.items():
            Xt = np.column_stack([np.ones(tr.sum()), X[tr]])
            A = Xt.T @ (Xt * wt[:, None])
            if np.linalg.cond(A) > 1e12:
                sse[m] = np.nan
                continue
            b = np.linalg.solve(A, Xt.T @ (wt * T[tr]))
            pred = np.column_stack([np.ones(te.sum()), X[te]]) @ b
            sse[m] += float((w[te] * (T[te] - pred) ** 2).sum())
    if sse0 <= 0:
        return {m: np.nan for m in preds}, removed
    return {m: 1.0 - sse[m] / sse0 for m in preds}, removed


# ------------------------------------------------------------------------------------------------ one feature's sides
class Sides:
    """Eligible sides of one feature table: stretches with positions, the side-level predictor rows and target masks."""

    def __init__(self, y, x, pos, side, person, conv, mi):
        y, x, pos = np.asarray(y, float), np.asarray(x, float), np.asarray(pos, int)
        ok = np.isfinite(y) & np.isfinite(x)
        y, x, pos, side, person, conv, mi = (a[ok] for a in (y, x, pos, side, person, conv, mi))
        u, sidx = np.unique(side, return_inverse=True)
        ns = u.size
        have = np.zeros((ns, 4), bool)
        for p in range(1, 5):
            have[sidx[pos == p], p - 1] = True
        elig = have.all(axis=1)
        r = elig[sidx]
        self.y, self.x, self.pos, self.mi = y[r], x[r], pos[r], mi[r]
        self.sidx = np.unique(sidx[r], return_inverse=True)[1]
        self.ns = int(self.sidx.max()) + 1 if r.any() else 0
        first = {}
        for p in (1, 2, 3):
            idx = np.full(self.ns, -1)
            sel = np.where(self.pos == p)[0]
            idx[self.sidx[sel]] = sel
            first[p] = idx
        self.prow = first
        self.mask = {t: self.pos >= t for t in (2, 4)}
        rows1 = first[1]
        self.person = np.asarray(person)[r][rows1]
        self.conv = np.asarray(conv)[r][rows1]
        self.xs = self.x[rows1]
        self.order = np.lexsort((self.pos, self.sidx))
        self.n_stretches = int(r.sum())

    def targets(self, y):
        out = {}
        for t, m in self.mask.items():
            s = np.bincount(self.sidx[m], y[m], self.ns)
            c = np.bincount(self.sidx[m], minlength=self.ns)
            out[t] = s / c
        return out

    def shuffled(self, keys):
        """Within each side, the defined values take the order of the shared keys; positions keep their places."""
        kf = keys[self.mi]
        o = self.order
        perm = np.lexsort((kf[o], self.sidx[o]))
        ys = np.empty_like(self.y)
        ys[o] = self.y[o][perm]
        return ys

    def gains(self, fold_of_person, w_person=None, y=None, partner_rule=True):
        y = self.y if y is None else y
        T = self.targets(y)
        w = np.ones(self.ns) if w_person is None else w_person[self.person]
        fold = fold_of_person[self.person]
        out, rem = {}, None
        for row in ROWS:
            yp = y[self.prow[PRED_POS[row]]]
            preds = {"A1": yp[:, None], "A4": self.xs[:, None], "A5": np.column_stack([self.xs, yp])}
            gn, removed = pooled_gains(T[TARGET_FROM[row]], preds, w, fold, self.conv, partner_rule)
            out[row] = gn
            rem = removed if rem is None else rem
        return out, rem


def as_array(G):
    """dict row -> dict model -> gain  ->  array [row, model]."""
    return np.array([[G[r][m] for m in MODELS] for r in ROWS])


# ------------------------------------------------------------------------------------------------ the real data
class Real:
    def __init__(self, M, features=None):
        self.features = list(features or g.FEATURES)
        self.n = int(M["_pid"].max()) + 1
        self.n_master = M.height
        self.S, self.Q0 = [], []
        for f in self.features:
            P = g._prep(M, f, g.MIN_PEOPLE, g.MAX_BIN)
            W, keep = P["W"], P["keep"]
            pos = P["d"]["pos"].to_numpy()[keep]
            self.S.append(Sides(P["y"], P["own"], pos, W["call"], P["gp"], W["conv"], P["mi"]))
            self.Q0.append((P, W))

    def evaluate(self, fold, w=None, keys=None):
        out, rem = [], []
        for S in self.S:
            ys = None if keys is None else S.shuffled(keys)
            G, r = S.gains(fold, w, ys)
            out.append(as_array(G)); rem.append(r)
        return np.array(out), np.array(rem)

    def point(self):
        return self.evaluate(fold_assign(rng_of(0, 0), self.n))

    def rep(self, kind, r):
        rng = rng_of(kind, r)
        if kind == 1:
            keys = rng.random(self.n_master)
            return self.evaluate(fold_assign(rng, self.n), None, keys)[0]
        pick = rng.integers(0, self.n, self.n)
        fold = fold_assign(rng, self.n)
        return self.evaluate(fold, np.bincount(pick, minlength=self.n).astype(float))[0]


def validate(M, log):
    """17ao point 9: the W13 fold and fit code reproduces Q's bin-0 gains (Q's sample, Q's point folds, partner rule off)."""
    import followup_q as q
    rows = []
    stored = {r["name"]: float(r["gain"]) for r in csv.DictReader(open(OUT / "followup_Q_gain_by_bin.csv"))
              if r["row_type"] == "feature" and r["curve"] == "held_out_gain" and r["bin"] == "0"}
    n = int(M["_pid"].max()) + 1
    fold_q = q.fold_assign(np.random.default_rng(np.random.SeedSequence([SEED0, q.CODE_Q, 0, 0])), n)
    for f in g.FEATURES:
        Fq = q.QFeat(M, f)
        r = Fq.rows[0]
        ref = q.pooled_gain(Fq.x[r], Fq.y[r], np.ones(r.size), fold_q[Fq.lp[r]])
        mine, _ = pooled_gains(Fq.y[r], {"A": Fq.x[r][:, None]}, np.ones(r.size), fold_q[Fq.lp[r]], np.zeros(r.size, int), partner_rule=False)
        rows.append(dict(check="reproduce_Q_bin0", feature=f, w13=mine["A"], q_function=ref, q_table=stored[f],
                         diff_function=abs(mine["A"] - ref), diff_table=abs(mine["A"] - stored[f]),
                         ok=bool(abs(mine["A"] - ref) <= 1e-9 and abs(mine["A"] - stored[f]) <= 1e-7)))
    bad = [r for r in rows if not r["ok"]]
    log(f"validation 1: {len(rows) - len(bad)}/{len(rows)} features reproduce Q's bin-0 gain (function 1e-9, stored 8-digit table 1e-7)")
    return rows, bad


# ------------------------------------------------------------------------------------------------ planted-answer run
def planted(M, n_ds, log):
    import followup_w1 as w1
    inp = w1.w0_inputs()
    P = g._prep(M, "i_rate", g.MIN_PEOPLE, g.MAX_BIN)
    W, keep = P["W"], P["keep"]
    pos = P["d"]["pos"].to_numpy()[keep]
    L = w1.compact(dict(person=W["person"], partner=W["partner"], conv=W["conv"], call=W["call"], pos=pos))
    m = np.concatenate([inp["m"], np.repeat(inp["m"][-1], max(0, int(L["pos"].max()) - inp["m"].size))])
    Wd = dict(call=L["call"], person=L["person"], n_calls=int(L["call"].max()) + 1, n_people=L["n_people"])
    out = np.full((2, n_ds, len(ROWS), len(MODELS)), np.nan)
    for gi in (0, 1):
        comp = dict(inp["comp"])
        if gi == 1:
            comp["var_person"] = 0.0
        for k in range(n_ds):
            rng = rng_of(50 + gi, k, 0)
            y = w1.zs(w1.generate(rng, L, comp, inp["phi"], inp["tau"], 0.0, True, m))
            x = e2.patterns(Wd, y)[0]
            S = Sides(y, x, L["pos"], L["call"], L["person"], L["conv"], np.arange(y.size))
            G, _ = S.gains(fold_assign(rng, L["n_people"]))
            out[gi, k] = as_array(G)
        log(f"planted G{gi}: {n_ds} datasets")
    return out


# ------------------------------------------------------------------------------------------------ tables
def pct(a):
    a = a[np.isfinite(a)]
    return (float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))) if a.size else (np.nan, np.nan)


def c13(A):
    """[.., row, model] -> C13 on A1: mean(p2, p3) - p1."""
    return (A[..., 2, 0] + A[..., 3, 0]) / 2 - A[..., 1, 0]


def summarize(features, pt, sh, rd, pl_):
    rows, con = [], []
    defs = g.row_defs(features)
    for rt, name, idx in defs:
        P, Sh, Rd = pt[idx].mean(0), sh[:, idx].mean(1), rd[:, idx].mean(1)
        for i, row in enumerate(ROWS):
            for j, mdl in enumerate(MODELS):
                lo, hi = pct(Rd[:, i, j])
                rec = dict(row_type=rt, name=name, row=row, model=mdl, gain=float(P[i, j]), lo=lo, hi=hi, shuffled_mean=float(np.nanmean(Sh[:, i, j])),
                           redraws_valid=int(np.isfinite(Rd[:, i, j]).sum()))
                if rt == "mean_over_features":
                    for gi in (0, 1):
                        pm = pl_[gi][:, i, j] if pl_ is not None else np.array([np.nan])   # one typical feature per dataset
                        rec[f"planted_G{gi}_mean"] = float(np.nanmean(pm)); rec[f"planted_G{gi}_lo"], rec[f"planted_G{gi}_hi"] = pct(pm)
                rows.append(rec)
        c, cs, cr = c13(P), c13(Sh), c13(Rd)
        p = (1 + int((cs[np.isfinite(cs)] >= c).sum())) / (1 + cs.size)
        mult = g.MULT[rt]
        add = (P[0, 2] - P[0, 1], Rd[:, 0, 2] - Rd[:, 0, 1])
        rec = dict(row_type=rt, name=name, C13=float(c), C13_lo=pct(cr)[0], C13_hi=pct(cr)[1], C13_p_shuffle=p, C13_p_corrected=min(1.0, p * mult),
                   A5_minus_A4_main=float(add[0]), A5_minus_A4_lo=pct(add[1])[0], A5_minus_A4_hi=pct(add[1])[1])
        if rt == "mean_over_features" and pl_ is not None:
            for gi in (0, 1):
                cp = c13(pl_[gi])
                rec[f"planted_G{gi}_C13_mean"] = float(np.nanmean(cp)); rec[f"planted_G{gi}_C13_lo"], rec[f"planted_G{gi}_C13_hi"] = pct(cp)
        con.append(rec)
    return rows, con


def write_csv(path, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["validate", "run", "planted", "summarize"])
    ap.add_argument("--reps", type=int, default=1000)
    ap.add_argument("--datasets", type=int, default=100)
    a = ap.parse_args(argv)
    if os.environ.get("STUDY1_MAIN_RUN") != "1":
        sys.exit("set STUDY1_MAIN_RUN=1")
    log = lambda s: print(time.strftime("%H:%M:%S"), s, flush=True)
    WORK.mkdir(parents=True, exist_ok=True)
    M = g.load_master()
    val_path = OUT / "followup_W13_validation.csv"
    if a.mode == "validate":
        rows, bad = validate(M, log)
        write_csv(val_path, rows)
        sys.exit(2 if bad else 0)
    if not val_path.exists() or any(r["ok"] != "True" for r in csv.DictReader(open(val_path)) if r["check"] == "reproduce_Q_bin0"):
        sys.exit("followup_W13_validation.csv is missing or failed: W13 is not run (17ao point 9)")
    if a.mode == "planted":
        out = planted(M, a.datasets, log)
        np.save(WORK / "planted.npy", out)
        g0, g1 = out[0, :, 0, 0].mean(), out[1, :, 0, 0].mean()
        log(f"validation 3: planted mean gain of the main row, G0 {g0:.4f}, G1 {g1:.4f} -> {'ok' if g1 <= g0 else 'FAILED'}")
        if g1 > g0:
            sys.exit(2)
        return
    R = Real(M)
    if a.mode == "run":
        pt, rem = R.point()
        np.save(WORK / "point.npy", pt); np.save(WORK / "removed.npy", rem)
        cnt = [dict(feature=f, sides=S.ns, people=int(np.unique(S.person).size), conversations=int(np.unique(S.conv).size), stretches=S.n_stretches,
                    **{f"removed_fold_{k}": int(rem[i][k]) for k in range(K)}) for i, (f, S) in enumerate(zip(R.features, R.S))]
        write_csv(OUT / "followup_W13_counts.csv", cnt)
        log(f"eligible sides per feature: {min(c['sides'] for c in cnt)} to {max(c['sides'] for c in cnt)}; people {min(c['people'] for c in cnt)} to {max(c['people'] for c in cnt)}")
        for kind in (1, 2):
            path = WORK / f"reps_k{kind}.npy"
            if path.exists():
                continue
            arr, t0 = np.empty((a.reps, len(R.features), len(ROWS), len(MODELS))), time.time()
            for r in range(a.reps):
                arr[r] = R.rep(kind, r)
                if (r + 1) % 100 == 0:
                    log(f"  kind {kind}: {r + 1}/{a.reps} elapsed {time.time() - t0:.0f}s")
            np.save(path, arr)
        log("run done")
        return
    pt = np.load(WORK / "point.npy")
    sh, rd = np.load(WORK / "reps_k1.npy"), np.load(WORK / "reps_k2.npy")
    pl_ = np.load(WORK / "planted.npy") if (WORK / "planted.npy").exists() else None
    cnt = list(csv.DictReader(open(OUT / "followup_W13_counts.csv")))
    small = [c["feature"] for c in cnt if int(c["sides"]) < 200 or int(c["people"]) < 100]
    if small:
        log(f"Q6: fewer than 200 sides or 100 people for {small}; only counts are reported for them")
    rows, con = summarize(R.features, pt, sh, rd, pl_)
    write_csv(OUT / "followup_W13_gains.csv", rows)
    write_csv(OUT / "followup_W13_contrast.csv", con)
    h = [r for r in rows if r["row_type"] == "mean_over_features" and r["row"] == "main" and r["model"] == "A1"][0]
    c = [r for r in con if r["row_type"] == "mean_over_features"][0]
    log(f"headline G(A1) main {h['gain']:.4f} [{h['lo']:.4f}, {h['hi']:.4f}]; planted G1 97.5th {h.get('planted_G1_hi', np.nan):.4f}")
    log(f"C13 {c['C13']:.4f} [{c['C13_lo']:.4f}, {c['C13_hi']:.4f}] p {c['C13_p_shuffle']:.4f}; planted G0 C13 97.5th {c.get('planted_G0_C13_hi', np.nan):.4f}")
    log(f"A5 - A4 (main) {c['A5_minus_A4_main']:.4f} [{c['A5_minus_A4_lo']:.4f}, {c['A5_minus_A4_hi']:.4f}]")


if __name__ == "__main__":
    main()
