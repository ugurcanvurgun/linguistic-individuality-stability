"""Follow-up W18 (research plan 17p, run as 17as): person-specific random slopes.
  W18a  Experiment 4 (practice) with an uncorrelated person slope of the centred conversation number; people with 3+ and 5+ calls.
  W18b  Experiment 1 (500-word shares, partner model) on people with 3+ calls, with and without a person slope of the standardised conversation number.
Both use crossed_reml.Crossed with `values` (random slopes; tested against statsmodels, tests/test_crossed_reml.py).
Re-draws: people with replacement, whole histories, every copy a new person with new partner (and person-call) codes (exp1_partner.bootstrap rule).
Seeds   W18a SeedSequence([20270101, 118, 1, feature index (+100 for 5+ calls), r]); W18b SeedSequence([20270101, 118, 2, 0, r]) (joint over features).
Usage   STUDY1_MAIN_RUN=1 OMP_NUM_THREADS=1 .venv/bin/python src/followup_w18.py {validate|run_a|run_b|summarize} [--reps N]"""
import argparse, csv, multiprocessing as mp, os, sys, time
from pathlib import Path

import numpy as np
import polars as pl

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import crossed_reml as cr  # noqa: E402
import exp1_partner as xp  # noqa: E402
import exp4_practice as e4  # noqa: E402
import followup_g as g  # noqa: E402
import study_exps as se  # noqa: E402

SEED0, CODE = 20270101, 118
OUT = g.OUT
WORK = ROOT / "data/derived/followup_w18"
CHUNK = 25


def rng_of(*k):
    return np.random.default_rng(np.random.SeedSequence([SEED0, CODE, *k]))


def init_data():
    se._init(se.load_windows("main"), se.Settings.from_config())


# ------------------------------------------------------------------------------------------------ resampling (exp1_partner.bootstrap rule)
def redraw_index(person_g, pick_counts):
    """Rows of a re-draw. person_g: global person index of each row; pick_counts: copies of each global person. Returns (row index, copy number,
    new person code)."""
    order = np.argsort(person_g, kind="stable")
    pg = person_g[order]
    NG = pick_counts.size
    st = np.searchsorted(pg, np.arange(NG))
    ln = np.bincount(pg, minlength=NG)
    idx, cp, newp = [], [], []
    nxt = 0
    for gi in np.where((pick_counts > 0) & (ln > 0))[0]:
        rows = order[st[gi]:st[gi] + ln[gi]]
        for c in range(pick_counts[gi]):
            idx.append(rows); cp.append(np.full(rows.size, c)); newp.append(np.full(rows.size, nxt)); nxt += 1
    return np.concatenate(idx), np.concatenate(cp), np.concatenate(newp)


# ------------------------------------------------------------------------------------------------ W18a: Experiment 4
def exp4_rows(f):
    """Person-call rows of study_exps.exp4_task for one feature: dict label -> (D, y, person key per row)."""
    d = se.feat_table("candor", se._G["S"].exp2_words, f).with_columns((pl.col("person") + pl.col("conv")).alias("call"))
    gg = d.group_by("call").agg(pl.col("person").first(), pl.col("partner").first(), pl.col("day").first(), pl.col(f).mean().alias("y"), pl.len().alias("n")).sort("call")
    sd, mu = float(np.std(d[f].to_numpy())), float(np.mean(d[f].to_numpy()))
    ycall = (gg["y"].to_numpy() - mu) / sd
    callid = se.codes(gg["call"].to_numpy())
    pkeys = gg["person"].to_numpy()
    pcode = se.codes(pkeys)
    out = {}
    for label, mc in (("3plus", 3), ("5plus", 5)):
        D = e4.build_calls(pcode, se.codes(gg["partner"].to_numpy()), callid, gg["day"].to_numpy(), gg["n"].to_numpy(), min_calls=mc)
        out[label] = (D, ycall[D["conv"].astype(int)])
    return out


def fit4(X, y, person, partner, slope):
    if slope:
        xc = X[:, 1] - X[:, 1].mean()
        f = cr.Crossed(X, [person, partner, person], values=[None, None, xc]).fit(y)
    else:
        f = cr.Crossed(X, [person, partner]).fit(y)
    return f


def run_a(reps, log):
    rows = []
    for fi, f in enumerate(g.FEATURES):
        R = exp4_rows(f)
        for label, (D, y) in R.items():
            X = e4.design(D)
            f0, f1 = fit4(X, y, D["person"], D["partner"], False), fit4(X, y, D["person"], D["partner"], True)
            P = D["n_people"]
            qmax = int(D["partner"].max()) + 1
            rng_k = fi + (100 if label == "5plus" else 0)
            b1 = np.full(reps, np.nan)
            for r in range(reps):
                rng = rng_of(1, rng_k, r)
                pick = np.bincount(rng.integers(0, P, P), minlength=P)
                idx, cp, newp = redraw_index(D["person"], pick)
                Dr = {k: (v[idx] if isinstance(v, np.ndarray) and v.size == D["person"].size else v) for k, v in D.items()}
                Xr = e4.design(Dr)                       # the design is rebuilt on the drawn rows (centred and scaled as in the main run)
                try:
                    b1[r] = fit4(Xr, y[idx], newp, D["partner"][idx] + cp * qmax, True)["beta"][1]
                except (np.linalg.LinAlgError, ValueError):
                    pass
            lo_m, hi_m = f1["beta"][1] - 1.96 * f1["se"][1], f1["beta"][1] + 1.96 * f1["se"][1]
            ok = b1[np.isfinite(b1)]
            lo_r, hi_r = (float(np.percentile(ok, 2.5)), float(np.percentile(ok, 97.5))) if ok.size else (np.nan, np.nan)
            wide = (min(lo_m, lo_r), max(hi_m, hi_r))
            rows.append(dict(feature=f, people=label, n_people=P, calls=int(D["person"].size),
                             slope_no_random=float(f0["beta"][1]), se_no_random=float(f0["se"][1]),
                             slope=float(f1["beta"][1]), se=float(f1["se"][1]), model_lo=lo_m, model_hi=hi_m, redraw_lo=lo_r, redraw_hi=hi_r,
                             redraws_valid=int(ok.size), slope_variance=float(f1["var"][2]), person_variance=float(f1["var"][0]),
                             practice_claimed=bool(wide[0] > 0 or wide[1] < 0), original_claim=bool(abs(f0["beta"][1] / f0["se"][1]) > 1.96),
                             at_bound=bool(f1["at_bound"])))
        log(f"W18a {f}: done")
    return rows


# ------------------------------------------------------------------------------------------------ W18b: Experiment 1
def exp1_rows(f, min_calls):
    """Rows of study_exps._exp1_partner_row at 500 words for people with >= min_calls sessions. Returns (y, person, partner, call, X, person keys)."""
    S = se._G["S"]
    d = se.feat_table("candor", S.exp1_words, f)
    sess = d.select("person", "conv", "day").unique().sort("person", "day", "conv").with_columns(pl.int_range(pl.len()).alias("sid"))
    if min_calls > 1:
        many = sess.group_by("person").agg(pl.len().alias("n")).filter(pl.col("n") >= min_calls)["person"]
        sess = sess.filter(pl.col("person").is_in(many.to_list())).with_columns(pl.int_range(pl.len()).alias("sid"))
    d = d.join(sess.select("person", "conv", "sid"), on=["person", "conv"])
    owner_s = se.codes(sess["person"].to_numpy())
    y = d[f].to_numpy().astype(float)
    sid = d["sid"].to_numpy()
    pid = se.codes(d["person"].to_numpy())
    day = sess["day"].to_numpy().astype(float)
    convn = se.rank_in_person(owner_s, day, np.arange(owner_s.size))
    partner = se.codes(d["partner"].to_numpy().astype(str))
    yy, person, partner, call, X = xp.design(pid, partner, sid, convn[sid], day[sid], y)
    return yy, person, partner, call, X, d["person"].to_numpy()


def fit1(y, person, partner, call, X, slope, start=None):
    if slope:
        f = cr.Crossed(X, [person, partner, call, person], values=[None, None, None, X[:, 1]]).fit(y, start=start)
    else:
        f = cr.Crossed(X, [person, partner, call]).fit(y, start=start)
    v = np.append(f["var"][:3], f["sigma2"])
    sh = v / v.sum()
    vs = float(f["var"][3]) if slope else 0.0
    avg = vs * float(np.mean(X[:, 1] ** 2))
    sh_avg = np.append(v, avg) / (v.sum() + avg)
    return dict(share=sh, share_avg=sh_avg[:4], slope_var=vs, theta=f["theta"], at_bound=bool(f["at_bound"]))


_B: dict = {}


def _init_b(feats, keys_all):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    init_data()
    _B["F"] = []
    for f in feats:
        y, p, q, c, X, keys = exp1_rows(f, 3)
        _B["F"].append((y, p, q, c, X, np.searchsorted(keys_all, keys)))
    _B["NG"] = keys_all.size


def task_b(t):
    r0, r1, work = t
    p = Path(work) / f"b_{r0:04d}.npy"
    if p.exists():
        return str(p), 0.0
    t0 = time.time()
    out = np.full((r1 - r0, len(_B["F"]), 2, 4), np.nan)
    for j, r in enumerate(range(r0, r1)):
        rng = rng_of(2, 0, r)
        pick = np.bincount(rng.integers(0, _B["NG"], _B["NG"]), minlength=_B["NG"])
        for fi, (y, pp, q, c, X, gi) in enumerate(_B["F"]):
            idx, cp, newp = redraw_index(gi, pick)
            qq = q[idx] + cp * (int(q.max()) + 1)
            cc = c[idx] + newp * (int(c.max()) + 1)      # every copy of a call is a new person-call
            try:
                out[j, fi, 0] = fit1(y[idx], newp, qq, cc, X[idx], False)["share"]
                out[j, fi, 1] = fit1(y[idx], newp, qq, cc, X[idx], True)["share"]
            except (np.linalg.LinAlgError, ValueError):
                pass
    tmp = p.with_suffix(".tmp.npy")
    np.save(tmp, out)
    os.replace(tmp, p)
    return str(p), time.time() - t0


def keys_b():
    ks = set()
    for f in g.FEATURES:
        ks |= set(exp1_rows(f, 3)[5].tolist())
    return np.array(sorted(ks))


# ------------------------------------------------------------------------------------------------ validation
def validate(log):
    rows = []
    t4 = {r["feature"]: r for r in csv.DictReader(open(ROOT / "outputs/tables/exp4_practice.csv"))}
    t1 = {r["feature"]: r for r in csv.DictReader(open(ROOT / "outputs/tables/exp1_trait_state.csv")) if r["corpus"] == "candor" and r["window_words"] == "500"}
    for f in g.FEATURES:
        R = exp4_rows(f)
        for label, (D, y) in R.items():
            b = fit4(e4.design(D), y, D["person"], D["partner"], False)["beta"][1]
            ref = float(t4[f][f"convnum_coef_{label}"])
            rows.append(dict(check=f"exp4_{label}_reproduced", feature=f, value=float(b), stored=ref, diff=abs(b - ref), ok=bool(abs(b - ref) <= 1e-6 * max(1, abs(ref)) + 5e-9)))
        y, p, q, c, X, _ = exp1_rows(f, 1)
        sh = fit1(y, p, q, c, X, False)["share"]
        for k, col in enumerate(("person_share", "partner_share", "conversation_share", "window_share")):
            ref = float(t1[f][col])
            rows.append(dict(check=f"exp1_{col}_reproduced", feature=f, value=float(sh[k]), stored=ref, diff=abs(sh[k] - ref), ok=bool(abs(sh[k] - ref) <= 1e-7)))
    bad = [r for r in rows if not r["ok"]]
    log(f"validation: {len(rows) - len(bad)}/{len(rows)} reproduce the main run")
    return rows, bad


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["validate", "run_a", "run_b", "summarize"])
    ap.add_argument("--reps", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args(argv)
    if os.environ.get("STUDY1_MAIN_RUN") != "1":
        sys.exit("set STUDY1_MAIN_RUN=1")
    log = lambda s: print(time.strftime("%H:%M:%S"), s, flush=True)
    WORK.mkdir(parents=True, exist_ok=True)
    init_data()
    val = OUT / "followup_W18_validation.csv"
    if a.mode == "validate":
        rows, bad = validate(log)
        g.write_csv(val, rows)
        for b in bad[:10]:
            log(f"  failing {b}")
        sys.exit(2 if bad else 0)
    if not val.exists() or any(r["ok"] != "True" for r in csv.DictReader(open(val))):
        sys.exit("followup_W18_validation.csv is missing or failed")
    if a.mode == "run_a":
        rows = run_a(a.reps, log)
        g.write_csv(OUT / "followup_W18a_practice.csv", rows)
        log(f"W18a claimed (wider interval): {sum(r['practice_claimed'] for r in rows if r['people'] == '3plus')} of 16 (3+ calls), "
            f"{sum(r['practice_claimed'] for r in rows if r['people'] == '5plus')} of 16 (5+ calls)")
        return
    keys_all = keys_b()
    if a.mode == "run_b":
        tasks = [(r0, min(r0 + CHUNK, a.reps), str(WORK)) for r0 in range(0, a.reps, CHUNK) if not (WORK / f"b_{r0:04d}.npy").exists()]
        log(f"W18b chunks to run: {len(tasks)} (workers {a.workers}); people {keys_all.size}")
        t0, done = time.time(), 0
        with mp.get_context("spawn").Pool(a.workers, initializer=_init_b, initargs=(g.FEATURES, keys_all)) as pool:
            for _ in pool.imap_unordered(task_b, tasks):
                done += 1
                log(f"  chunks {done}/{len(tasks)} elapsed {time.time() - t0:.0f}s")
        return
    # summarize W18b
    pts = []
    for f in g.FEATURES:
        y, p, q, c, X, _ = exp1_rows(f, 3)
        f0, f1 = fit1(y, p, q, c, X, False), fit1(y, p, q, c, X, True)
        pts.append((f, f0, f1, int(np.unique(p).size), int(y.size)))
    rd = np.concatenate([np.load(WORK / f"b_{r0:04d}.npy") for r0 in range(0, a.reps, CHUNK)])
    diff = np.nanmean(rd[:, :, 1, 0], axis=1) - np.nanmean(rd[:, :, 0, 0], axis=1)
    ok = diff[np.isfinite(diff)]
    lo, hi = float(np.percentile(ok, 2.5)), float(np.percentile(ok, 97.5))
    rows = []
    names = ("person", "partner", "person_call", "window")
    for f, f0, f1, npp, nr in pts:
        rec = dict(feature=f, people=npp, windows=nr, slope_variance=f1["slope_var"], at_bound=f1["at_bound"])
        for k, nm in enumerate(names):
            rec[f"{nm}_share_no_slope"] = float(f0["share"][k]); rec[f"{nm}_share_slope"] = float(f1["share"][k])
            rec[f"{nm}_share_slope_row_average"] = float(f1["share_avg"][k]); rec[f"{nm}_share_diff"] = float(f1["share"][k] - f0["share"][k])
        rec["person_share_moves_more_than_0_02"] = bool(abs(rec["person_share_diff"]) > 0.02)
        rows.append(rec)
    m0 = float(np.mean([r["person_share_no_slope"] for r in rows])); m1 = float(np.mean([r["person_share_slope"] for r in rows]))
    rows.append(dict(feature="mean_over_features", person_share_no_slope=m0, person_share_slope=m1, person_share_diff=m1 - m0,
                     person_share_diff_lo=lo, person_share_diff_hi=hi, redraws_valid=int(ok.size)))
    g.write_csv(OUT / "followup_W18b_shares.csv", rows)
    log(f"W18b 16-feature mean person share: {m0:.4f} without slope, {m1:.4f} with; difference {m1 - m0:.4f} [{lo:.4f}, {hi:.4f}]")
    log(f"features moving > 0.02: {[r['feature'] for r in rows[:-1] if r['person_share_moves_more_than_0_02']]}")


if __name__ == "__main__":
    main()
