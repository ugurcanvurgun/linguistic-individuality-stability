"""Follow-up W12c (16d optional extension, run as 17af): level of the clock-bin shuffle test of C under a flat slope. Invented data on the CANDOR main
clock-bin layout, the follow-up S generator with d = 0 in four settings (c0 none, c3 AR(1) residuals, c6 changing bin means, c7 both), 200 datasets,
200 within-call shuffles, the full crossed model per bin.
Usage: STUDY1_MAIN_RUN=1 OMP_NUM_THREADS=1 python src/followup_w12c.py {means|run|summarize}"""
from __future__ import annotations
import argparse, json, math, os, sys, time
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import exp2_minutes as e2  # noqa: E402
import followup_w1 as w1  # noqa: E402
SEED0, CODE = 20270101, 112
OUT, WORK = w1.OUT, ROOT / "data/derived/followup_w12c"
SETTINGS = {0: dict(ar=False, means=False), 3: dict(ar=True, means=False), 6: dict(ar=False, means=True), 7: dict(ar=True, means=True)}
N_DS, N_SH = 200, 200


def rng_for(s, k, r):
    return np.random.default_rng(np.random.SeedSequence([SEED0, CODE, s, k, r]))


def bin_means(nb):
    """Mean over the 16 features of the z-scored G version 0 values per clock bin (17af), scaled to the generator's total variance."""
    import followup_g as g
    R = g.get_runner(g.make_spec(0, g.FEATURES))
    m = np.zeros(nb)
    for x in R.feats:
        m += np.array([x.y[r].mean() for r in x.rows])[:nb]
    return m / len(R.feats) * math.sqrt(e2.VP + e2.VS + e2.VC + e2.VE)


def generate(rng, W, ar, m, phi):
    P, nc = W["n_people"], W["n_calls"]
    theta = rng.normal(0, np.sqrt(e2.VP), P)
    state = rng.normal(0, np.sqrt(e2.VS), nc)
    _, cinv = np.unique(W["conv"], return_inverse=True)
    conv = rng.normal(0, np.sqrt(e2.VC), cinv.max() + 1)
    u = rng.normal(0, 1, W["person"].size)
    e = np.sqrt(e2.VE) * u
    if ar:   # rows are in call order and, within a call, in time order (load_windows)
        same = np.r_[False, W["call"][1:] == W["call"][:-1]]
        c = math.sqrt(1 - phi ** 2)
        for i in np.where(same)[0]:
            e[i] = phi * e[i - 1] + c * np.sqrt(e2.VE) * u[i]
    y = theta[W["person"]] + state[W["call"]] + conv[cinv] + e
    if m is not None:
        b = np.clip(W["bin"], 0, None)
        y = y + np.where(W["bin"] >= 0, m[b], 0.0)
    return y


_G: dict = {}
def _init(W, m, phi):
    os.environ.setdefault("OMP_NUM_THREADS", "1"); _G.update(W=W, m=m, phi=phi)
def path(work, s, k):
    return Path(work) / f"c_s{s}_{k:03d}.npz"
def task(t):
    s, k, work = t
    p = path(work, s, k)
    if p.exists():
        return str(p), 0.0
    t0 = time.time(); S = SETTINGS[s]
    y = w1.zs(generate(rng_for(s, k, 0), _G["W"], S["ar"], _G["m"] if S["means"] else None, _G["phi"]))
    E = w1.Est(_G["W"], y)
    sh = []
    for r in range(1, N_SH + 1):
        ys = e2.shuffle_within_calls(E.W, E.y, rng_for(s, k, r))
        b = np.empty(E.B)
        for j, (D, rr, th) in enumerate(zip(E.designs, E.rows, E.th)):
            f = D.fit(ys[rr], start=th); b[j] = E._b(f)
        sh.append(b)
    tmp = p.with_suffix(".tmp.npz"); np.savez(tmp, point=E.beta, shuffle=np.array(sh), bound_point=E.bound_point, seconds=time.time() - t0); os.replace(tmp, p)
    return str(p), time.time() - t0


def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n); h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (c - h) / d, (c + h) / d


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["test", "run", "summarize"])
    a = ap.parse_args(argv)
    if os.environ.get("STUDY1_MAIN_RUN") != "1":
        sys.exit("set STUDY1_MAIN_RUN=1")
    W = e2.load_windows()
    W = {k: v for k, v in W.items()}
    keep = W["bin"] >= 0
    if not keep.all():   # windows beyond the kept bins are not part of the clock-bin fits
        W = {k: (v[keep] if isinstance(v, np.ndarray) and v.ndim == 1 and v.size == keep.size else v) for k, v in W.items()}
    m = bin_means(W["n_bins"]); phi = w1.w0_inputs()["phi"]
    work = Path("/tmp/w12c_test" if a.mode == "test" else WORK); work.mkdir(parents=True, exist_ok=True)
    if a.mode in ("test", "run"):
        n = 2 if a.mode == "test" else N_DS
        tasks = [(s, k, str(work)) for s in SETTINGS for k in range(n) if not path(work, s, k).exists()]
        print(f"bin means {np.round(m, 3).tolist()}, phi {phi:.3f}; datasets to run {len(tasks)}", flush=True)
        nw, _ = w1.par.workers()
        w1.pool_run(task, tasks, nw, _init, (W, m, phi), work, len(SETTINGS) * n, "W12c datasets")
        if a.mode == "test":
            for f in sorted(work.glob("*.npz")):
                d = np.load(f); print(f.name, np.round(d["point"], 3).tolist(), round(float(d["seconds"])))
            return
    rows, line = [], []
    for s in SETTINGS:
        ps, pts, shs = [], [], []
        for k in range(N_DS):
            d = np.load(path(work, s, k))
            C = d["point"][1:].mean() - d["point"][0]; Cs = d["shuffle"][:, 1:].mean(1) - d["shuffle"][:, 0]
            ps.append((1 + int((Cs[np.isfinite(Cs)] >= C).sum())) / (1 + N_SH) if np.isfinite(C) else np.nan)
            pts.append(d["point"]); shs.append(np.nanmean(d["shuffle"], 0))
        ps = np.array(ps); k_, n_ = int((ps <= 0.05).sum()), int(np.isfinite(ps).sum()); lo, hi = wilson(k_, n_)
        rows.append(dict(setting=f"c{s}", ar=SETTINGS[s]["ar"], changing_means=SETTINGS[s]["means"], datasets=n_, rejected=k_, rate=k_ / n_,
                         rate_lo=lo, rate_hi=hi, within_8_percent=bool(k_ / n_ <= 0.08)))
        dm = np.nanmean(shs, 0) - np.nanmean(pts, 0)
        line += [dict(setting=f"c{s}", bin=b, shuffled_minus_mean_point=float(dm[b]), within_0_02=bool(abs(dm[b]) <= 0.02)) for b in range(dm.size)]
    w1r = __import__("followup_w1_rules")
    w1r.write_csv(OUT / "followup_W12c_level.csv", rows); w1r.write_csv(OUT / "followup_W12c_shuffled_line.csv", line)
    for r in rows:
        print(r)
    print("worst line gap", max(abs(x["shuffled_minus_mean_point"]) for x in line))


if __name__ == "__main__":
    main()
