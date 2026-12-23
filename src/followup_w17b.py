"""Follow-up W17b part (b2) (research plan 17e(b), run as 17ar): level of the clock-bin shuffle test of C for the topic-directions model (G version 4)
under a flat slope. Invented data on the version 4 layout of the feature whose values the ten topic components explain best (worst case), the follow-up S
generator with AR(1) residuals and flat bin means (W12c setting c3) plus a topic part, the crossed model with intercept, own pattern and the ten
components per bin, and the version 4 shuffle (outcome permuted inside each call, the designs, with their topic components, unchanged).

Usage: STUDY1_MAIN_RUN=1 OMP_NUM_THREADS=1 .venv/bin/python src/followup_w17b.py {test|run|summarize}"""
import argparse, csv, math, os, sys, time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import exp2_minutes as e2  # noqa: E402
import followup_g as g  # noqa: E402
import followup_w1 as w1  # noqa: E402
import followup_w12c as w12c  # noqa: E402
import study_exps as se  # noqa: E402

SEED0, CODE, SERIES = 20270101, 117, 20
OUT, WORK = g.OUT, ROOT / "data/derived/followup_w17b"
N_DS, N_SH = 200, 200


def rng_for(k, r):
    return np.random.default_rng(np.random.SeedSequence([SEED0, CODE, SERIES, k, r]))


class EstT(w1.Est):
    """w1.Est with the ten topic components in the fixed part (version 4 design)."""

    def __init__(self, Wd, y, cov):
        self.cov = cov
        super().__init__(Wd, y)

    def X(self, r, own=None):
        return np.column_stack([np.ones(r.size), (self.own if own is None else own)[r], self.cov[r]])


def layout():
    """Version 4 layout of the feature with the largest topic R-squared; returns (W, cov, info)."""
    M = g.load_master(topic=True)
    best = None
    for f in g.FEATURES:
        P = g._prep(M, f, g.MIN_PEOPLE, g.MAX_BIN)
        cov = P["d"].select(se.TOPIC_COLS).to_numpy().astype(float)[P["keep"]]
        X = np.column_stack([np.ones(cov.shape[0]), cov])
        b, *_ = np.linalg.lstsq(X, P["y"], rcond=None)
        r2 = 1 - ((P["y"] - X @ b) ** 2).sum() / ((P["y"] - P["y"].mean()) ** 2).sum()
        if best is None or r2 > best[1]:
            best = (f, float(r2), b[1:], P, cov)
    f, r2, gamma, P, cov = best
    W = dict(P["W"])
    call, minute = W["call"], W["minute"]
    if (np.diff(call) < 0).any() or ((np.diff(call) == 0) & (np.diff(minute) < 0)).any():
        sys.exit("rows are not in call order and time order (17ar note)")
    return W, cov, dict(feature=f, r2=r2, gamma=gamma)


def generate(rng, W, cov, gamma, phi):
    y = w12c.generate(rng, W, True, None, phi)
    t = (cov - cov.mean(0)) @ gamma
    return y + t * math.sqrt(e2.VP + e2.VS + e2.VC + e2.VE)


_G: dict = {}


def _init(W, cov, gamma, phi):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    _G.update(W=W, cov=cov, gamma=gamma, phi=phi)


def path(work, k):
    return Path(work) / f"t_{k:03d}.npz"


def task(t):
    k, work = t
    p = path(work, k)
    if p.exists():
        return str(p), 0.0
    t0 = time.time()
    W, cov = _G["W"], _G["cov"]
    y = w1.zs(generate(rng_for(k, 0), W, cov, _G["gamma"], _G["phi"]))
    own = e2.patterns(W, y)[0]
    ok = np.isfinite(own)
    Wk = {kk: (v[ok] if isinstance(v, np.ndarray) and v.ndim == 1 and v.size == ok.size else v) for kk, v in W.items()}
    E = EstT(Wk, y[ok], cov[ok])
    sh = []
    for r in range(1, N_SH + 1):
        ys = e2.shuffle_within_calls(E.W, E.y, rng_for(k, r))
        b = np.empty(E.B)
        for j, (D, rr, th) in enumerate(zip(E.designs, E.rows, E.th)):
            fit = D.fit(ys[rr], start=th)
            b[j] = E._b(fit)
        sh.append(b)
    tmp = p.with_suffix(".tmp.npz")
    np.savez(tmp, point=E.beta, shuffle=np.array(sh), bound_point=E.bound_point, seconds=time.time() - t0)
    os.replace(tmp, p)
    return str(p), time.time() - t0


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["test", "run", "summarize"])
    a = ap.parse_args(argv)
    if os.environ.get("STUDY1_MAIN_RUN") != "1":
        sys.exit("set STUDY1_MAIN_RUN=1")
    W, cov, info = layout()
    phi = w1.w0_inputs()["phi"]
    print(f"worst-case feature {info['feature']}, topic R-squared {info['r2']:.4f}; rows {cov.shape[0]}, bins {W['n_bins']}, phi {phi:.3f}", flush=True)
    work = Path("/tmp/w17b_test" if a.mode == "test" else WORK)
    work.mkdir(parents=True, exist_ok=True)
    if a.mode in ("test", "run"):
        n = 2 if a.mode == "test" else N_DS
        tasks = [(k, str(work)) for k in range(n) if not path(work, k).exists()]
        nw, _ = w1.par.workers()
        w1.pool_run(task, tasks, nw, _init, (W, cov, info["gamma"], phi), work, n, "W17b datasets")
        if a.mode == "test":
            for f in sorted(work.glob("*.npz")):
                d = np.load(f)
                print(f.name, np.round(d["point"], 3).tolist(), round(float(d["seconds"])))
            return
    ps, pts, shs, bound = [], [], [], 0
    for k in range(N_DS):
        d = np.load(path(work, k))
        C = d["point"][1:].mean() - d["point"][0]
        Cs = d["shuffle"][:, 1:].mean(1) - d["shuffle"][:, 0]
        ps.append((1 + int((Cs[np.isfinite(Cs)] >= C).sum())) / (1 + N_SH) if np.isfinite(C) else np.nan)
        pts.append(d["point"]); shs.append(np.nanmean(d["shuffle"], 0)); bound += int(d["bound_point"])
    ps = np.array(ps)
    k_, n_ = int((ps <= 0.05).sum()), int(np.isfinite(ps).sum())
    lo, hi = w12c.wilson(k_, n_)
    dm = np.nanmean(shs, 0) - np.nanmean(pts, 0)
    rows = [dict(feature=info["feature"], topic_r2=info["r2"], datasets=n_, rejected=k_, rate=k_ / n_, rate_lo=lo, rate_hi=hi,
                 within_8_percent=bool(k_ / n_ <= 0.08), point_fits_at_bound=bound)]
    line = [dict(bin=b, shuffled_minus_mean_point=float(dm[b]), within_0_02=bool(abs(dm[b]) <= 0.02)) for b in range(dm.size)]
    g.write_csv(OUT / "followup_W17b_level.csv", rows)
    g.write_csv(OUT / "followup_W17b_shuffled_line.csv", line)
    print(rows[0])
    print("worst line gap", max(abs(x["shuffled_minus_mean_point"]) for x in line))


if __name__ == "__main__":
    main()
