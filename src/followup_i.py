"""Follow-up I (research plan 12h; simulated data with a planted answer on the real layout; follow-up, planned after the main results; the main results are
unchanged). What the main estimator returns when the truth is a person pattern that is present from the first stretch, so that the observed level can be read
against it, and the bias of the estimator for the rise and for the contrast C.
Step i   per feature (z-scored as in the main run), one crossed REML fit of all 250-word stretches of bins 0 to 10 pooled, WITHOUT the own pattern:
         y = intercept + (1|person) + (1|partner) + (1|conversation) + residual; version I-call adds (1|person-call).
Step ii  values on the real layout (data/derived/layout_candor_main.parquet for the 14 features without missing stretches; the main stretch table for
         um_ratio and speech_rate, which have missing stretches):  value = a(bin) x person effect + partner effect + conversation effect (+ person-call effect)
         + residual, effects normal with the estimated variances; shapes: constant a = 1, build-up a(b) = min(1, 0.1 + 0.9 b / 4) (R4); 200 datasets per feature;
         the same standard normal draws for both shapes and both variance versions (the person-call draws come last).
Step iii the main estimator in every bin (own pattern = mean of the person's stretches in the other calls, exact REML with person, partner and conversation
         intercepts), point fits only; also for people with exactly 2 calls and with 3 or more (own pattern from all other calls, as in G5).
Seeds    SeedSequence([20270101, 73, f, d]) with 73 = ASCII "I", f = feature number (order of 12f), d = dataset 0 to 199. Variance fits use no random numbers.
Modes    variances | run (variances, simulations, tables)
Usage    STUDY1_MAIN_RUN=1 OMP_NUM_THREADS=1 .venv/bin/python src/followup_i.py run
"""
from __future__ import annotations
import argparse
import csv
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path
import numpy as np
import polars as pl
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import par  # noqa: E402
import exp2_minutes as e2  # noqa: E402
import followup_g as g  # noqa: E402
import study_exps as se  # noqa: E402
SEED0 = 20270101
CODE_I = 73                                   # ASCII "I"
N_DATASETS = 200
CHUNK = 10
LAYOUT = ROOT / "data/derived/layout_candor_main.parquet"
WORK = ROOT / "data/derived/followup_i"
OUT = g.OUT
GROUPS = {0: "all people", 2: "exactly 2 calls", 3: "3 or more calls"}       # codes used in the tables (calls_group)
SHAPES = {True: lambda B: np.ones(B), False: lambda B: np.minimum(1.0, 0.1 + 0.9 * np.arange(B) / 4.0)}     # key: constant?
# ------------------------------------------------------------------------------------------------ step i
def variance_components(W, y, call_term=False):
    """One pooled crossed REML fit of all stretches of the window dict W (values y), without the own pattern. Returns variances and flags."""
    import crossed_reml as cr
    facs = [W["person"], W["partner"], W["conv"]] + ([W["call"]] if call_term else [])
    f = cr.Crossed(np.ones((y.size, 1)), facs).fit(y)
    names = ["person", "partner", "conversation"] + (["person_call"] if call_term else [])
    out = {f"var_{n}": float(v) for n, v in zip(names, f["var"])}
    out["var_residual"] = float(f["sigma2"])
    out["converged"] = bool(f["converged"])
    out["on_boundary"] = bool(np.any(f["theta"] < 1e-4))
    return out
# ------------------------------------------------------------------------------------------------ step ii: planted values
def standard_draws(rng, W):
    """Standard normal draws for one dataset in a fixed order: person, partner level, conversation level, residual, then person-call."""
    nq = np.unique(W["partner"]).size
    nc = np.unique(W["conv"]).size
    return dict(person=rng.standard_normal(W["n_people"]), partner=rng.standard_normal(nq), conv=rng.standard_normal(nc),
                resid=rng.standard_normal(W["person"].size), call=rng.standard_normal(W["n_calls"]))
def planted_values(W, z, var, a, call_term=False):
    """value = a(bin) x person effect + partner effect + conversation effect (+ person-call effect) + residual. var = dict from variance_components."""
    pq = np.unique(W["partner"], return_inverse=True)[1]
    cq = np.unique(W["conv"], return_inverse=True)[1]
    y = (a[W["bin"]] * np.sqrt(var["var_person"]) * z["person"][W["person"]] + np.sqrt(var["var_partner"]) * z["partner"][pq]
         + np.sqrt(var["var_conversation"]) * z["conv"][cq] + np.sqrt(var["var_residual"]) * z["resid"])
    if call_term:
        y = y + np.sqrt(var["var_person_call"]) * z["call"][W["call"]]
    return y
# ------------------------------------------------------------------------------------------------ step iii: estimator
def set_x(d, X):
    """Replace the fixed-effect matrix of a `crossed_reml.Crossed` design (the random-effect structure stays; used because the own pattern changes with the data)."""
    d.X = np.asarray(X, float)
    d.ZtX = np.asarray(d.Z.T @ d.X)
    d.XtX = d.X.T @ d.X
class Estimator:
    """Main estimator for one layout: own pattern from the other calls, one exact REML fit per bin and group of people (row-level masks)."""
    def __init__(self, W, groups):
        import crossed_reml as cr
        self.W, self.groups, self.cr = W, groups, cr
        self.B = W["n_bins"]
        self.designs, self.rows, self.th = {}, {}, {}
    def _design(self, gname, b, own, ok):
        key = (gname, b)
        if key not in self.rows:
            r = np.where(ok & self.groups[gname] & (self.W["bin"] == b))[0]
            self.rows[key] = r
            self.designs[key] = self.cr.Crossed(np.column_stack([np.ones(r.size), own[r]]), [self.W["person"][r], self.W["partner"][r], self.W["conv"][r]])
        return self.designs[key], self.rows[key]
    def betas(self, y):
        """Returns {group: (beta per bin, se per bin)}; the own pattern is the same for all groups."""
        own = e2.patterns(self.W, y)[0]
        ok = np.isfinite(own)
        out = {}
        for gname in self.groups:
            bb, ss = np.empty(self.B), np.empty(self.B)
            for b in range(self.B):
                d, r = self._design(gname, b, own, ok)
                set_x(d, np.column_stack([np.ones(r.size), own[r]]))
                f = d.fit(y[r], start=self.th.get((gname, b)))
                self.th[(gname, b)] = f["theta"]
                bb[b], ss[b] = f["beta"][1], f["se"][1]
            out[gname] = (bb, ss)
        return out
def rise_and_contrast(beta, se_):
    return e2.plateau_rise(beta, se_)[1], float(np.mean(beta[1:]) - beta[0])
# ------------------------------------------------------------------------------------------------ the 16 features
def calls_per_person_layout():
    l = pl.read_parquet(LAYOUT).filter(pl.col("n_win") > 0)
    c = l.group_by("person").agg(pl.len().alias("n")).sort("person")
    return dict(zip(c["person"].to_list(), c["n"].to_list()))
def calls_per_person_table(M):
    c = M.group_by("_pid").agg(pl.col("conv").n_unique().alias("n")).sort("_pid")
    return dict(zip(c["_pid"].to_list(), c["n"].to_list()))
def group_masks(calls_of_row):
    """Row-level masks from the number of calls of the person of each row."""
    return {0: np.ones(calls_of_row.size, bool), 2: calls_of_row == 2, 3: calls_of_row >= 3}
class FeatureLayout:
    """What one feature needs: the stretch table (for variances) and the layout windows (for the simulation), with group masks."""
    def __init__(self, M, f, layout_calls, table_calls):
        self.f = f
        P = g._prep(M, f, g.MIN_PEOPLE, g.MAX_BIN)
        self.Wt, self.yt = P["W"], P["y"]
        self.gap = bool(P["d"].height < M.height)
        calls_t = np.array([table_calls[int(x)] for x in P["gp"]])
        if self.gap:                                           # um_ratio, speech_rate: the stretches that have a value, from the main table
            self.W, self.groups = self.Wt, group_masks(calls_t)
            self.layout_matches = np.nan
        else:
            Wl = e2.load_windows(LAYOUT, min_people=g.MIN_PEOPLE, max_bin=g.MAX_BIN)
            self.W = Wl
            self.groups = group_masks(np.array([layout_calls[int(x)] for x in Wl["person_orig"][Wl["person"]]]))
            same = (Wl["person"].size == self.Wt["person"].size and Wl["n_bins"] == self.Wt["n_bins"]
                    and np.array_equal(np.bincount(Wl["bin"]), np.bincount(self.Wt["bin"])) and Wl["n_people"] == self.Wt["n_people"])
            self.layout_matches = float(same)
def simulate_task(task):
    """Datasets d0..d1-1 of one feature: for each, both shapes x both variance versions x three groups, point fits only. Saved to a chunk file."""
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    fi, d0, d1, work = task
    path = Path(work) / f"I_f{fi:02d}_d{d0:04d}.npz"
    if path.exists():
        return str(path), 0.0
    t0 = time.time()
    f = g.FEATURES[fi]
    ctx = _context()
    FL = FeatureLayout(ctx["M"], f, ctx["layout_calls"], ctx["table_calls"])
    var = json.loads((Path(work) / "variances.json").read_text())[f]
    est = Estimator(FL.W, FL.groups)
    n = d1 - d0
    B = FL.W["n_bins"]
    beta = np.full((n, 2, 2, 3, B), np.nan)       # dataset, shape (constant, build-up), variance version (4 components, with person-call), group, bin
    rise = np.full((n, 2, 2, 3), np.nan)
    C = np.full((n, 2, 2, 3), np.nan)
    for i, d in enumerate(range(d0, d1)):
        z = standard_draws(np.random.default_rng(np.random.SeedSequence([SEED0, CODE_I, fi, d])), FL.W)
        for si, constant in enumerate((True, False)):
            a = SHAPES[constant](B)
            for vi, call_term in enumerate((False, True)):
                y = planted_values(FL.W, z, var["call" if call_term else "base"], a, call_term)
                for gi, (gname, (bb, ss)) in enumerate(est.betas(y).items()):
                    beta[i, si, vi, gi] = bb
                    rise[i, si, vi, gi], C[i, si, vi, gi] = rise_and_contrast(bb, ss)
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, beta=beta, rise=rise, C=C, seconds=time.time() - t0)
    os.replace(tmp, path)
    return str(path), time.time() - t0
_CTX: dict = {}
def _context():
    if not _CTX:
        M = g.load_master()
        _CTX.update(M=M, layout_calls=calls_per_person_layout(), table_calls=calls_per_person_table(M))
    return _CTX
def variances(work=WORK):
    """Step i for all 16 features, both versions; writes work/variances.json and returns the table rows."""
    ctx = _context()
    out, rows = {}, []
    for fi, f in enumerate(g.FEATURES):
        FL = FeatureLayout(ctx["M"], f, ctx["layout_calls"], ctx["table_calls"])
        base = variance_components(FL.Wt, FL.yt, False)
        call = variance_components(FL.Wt, FL.yt, True)
        out[f] = dict(base=base, call=call)
        for vi, v in enumerate((base, call)):
            rows.append(dict(feature=f, person_call_term=bool(vi), stretches=int(FL.Wt["person"].size), people=int(FL.Wt["n_people"]), simulation_layout_stretches=int(FL.W["person"].size),
                             layout_matches_table=FL.layout_matches, **v, total=float(sum(x for k, x in v.items() if k.startswith("var_")))))
    Path(work).mkdir(parents=True, exist_ok=True)
    (Path(work) / "variances.json").write_text(json.dumps(out, indent=1))
    return rows
def run_simulations(work, features=None, n_datasets=N_DATASETS, chunk=CHUNK, nw=None, mn=None, log=print):
    if nw is None:
        nw, mn = par.workers()
    fis = [g.FEATURES.index(f) for f in (features or g.FEATURES)]
    tasks = [(fi, d0, min(d0 + chunk, n_datasets), str(work)) for fi in fis for d0 in range(0, n_datasets, chunk) if not (Path(work) / f"I_f{fi:02d}_d{d0:04d}.npz").exists()]
    total, done, t0 = len(tasks), 0, time.time()
    log(f"chunks to run: {total} (workers {nw})")
    if not total:
        return
    def tick():
        el = time.time() - t0
        log(f"  chunks {done}/{total} elapsed {el:.0f}s eta {el / max(done, 1) * (total - done):.0f}s")
    if nw <= 1:
        for t in tasks:
            simulate_task(t); done += 1
            if done % 5 == 0 or done == total:
                tick()
        return
    with mp.get_context("spawn").Pool(nw) as pool:
        for _ in pool.imap_unordered(simulate_task, par.guarded(iter(tasks), mn), chunksize=1):
            done += 1
            if done % 5 == 0 or done == total:
                tick()
def load_all(work, fis, n_datasets=N_DATASETS, chunk=CHUNK):
    """beta [nf, D, 2, 2, 3, B], rise [nf, D, 2, 2, 3], C, seconds."""
    B_, R_, C_, sec = [], [], [], 0.0
    for fi in fis:
        ps = [np.load(Path(work) / f"I_f{fi:02d}_d{d0:04d}.npz") for d0 in range(0, n_datasets, chunk)]
        B_.append(np.concatenate([p["beta"] for p in ps])); R_.append(np.concatenate([p["rise"] for p in ps])); C_.append(np.concatenate([p["C"] for p in ps]))
        sec += float(sum(p["seconds"] for p in ps))
    return np.array(B_), np.array(R_), np.array(C_), sec
# ------------------------------------------------------------------------------------------------ tables
def pr(x, axis=0):
    return np.nanmean(x, axis=axis), np.nanpercentile(x, 2.5, axis=axis), np.nanpercentile(x, 97.5, axis=axis)
def observed_series(features, series_csv, curves_csv):
    """Observed match per bin: all people from the main run (exp2_curves.csv); strata and the 16-feature band from G (followup_G_series.csv) when present."""
    obs = {}
    for r in csv.DictReader(open(curves_csv)):
        if r["curve"] == "self_match" and r["variant"] == "main" and r["corpus"] == "candor" and r["subset"] == "all":
            obs.setdefault((r["feature"], 0), {})[int(r["bin"])] = (float(r["coefficient"]), np.nan, np.nan)
    if Path(series_csv).exists():
        for r in csv.DictReader(open(series_csv)):
            if r["curve"] != "self_match":
                continue
            gi = {"0": 0, "2": 2, "3": 3}.get(r["version"])
            if gi is None:
                continue
            key = (r["name"] if r["row_type"] == "feature" else "all", gi)
            if r["row_type"] == "family":
                continue
            if gi == 0 and key[0] != "all":
                continue                                      # all-people features: the main run itself
            obs.setdefault(key, {})[int(r["bin"])] = (float(r["coefficient"]), float(r["lo"]), float(r["hi"]))
    if all((f, 0) in obs for f in features) and ("all", 0) not in obs:
        B = len(obs[(features[0], 0)])
        obs[("all", 0)] = {b: (float(np.mean([obs[(f, 0)][b][0] for f in features])), np.nan, np.nan) for b in range(B)}
    return obs
def tables(work, out, features, n_datasets=N_DATASETS, series_csv=None, curves_csv=None):
    fis = [g.FEATURES.index(f) for f in features]
    beta, rise, C, sec = load_all(work, fis, n_datasets)
    nf, D, _, _, _, B = beta.shape
    names = list(features) + ["all"]
    def with_mean(a):                       # append the plain mean over features within a dataset (axis 0)
        return np.concatenate([a, a.mean(axis=0, keepdims=True)], axis=0)
    beta_m, rise_m, C_m = with_mean(beta), with_mean(rise), with_mean(C)
    rt = lambda n: "mean_over_features" if n == "all" else "feature"
    exp_rows, bias_rows = [], []
    for ni, n in enumerate(names):
        for si, constant in enumerate((True, False)):
            for vi, call_term in enumerate((False, True)):
                for gi, gcode in enumerate((0, 2, 3)):
                    m, lo, hi = pr(beta_m[ni, :, si, vi, gi, :], 0)
                    for b in range(B):
                        exp_rows.append(dict(row_type=rt(n), name=n, calls_group=gcode, shape_constant=constant, person_call_term=call_term, bin=b, minute_start=3.0 * b,
                                             expected_match=float(m[b]), sim_lo=float(lo[b]), sim_hi=float(hi[b]), datasets=D))
                    rm, rlo, rhi = pr(rise_m[ni, :, si, vi, gi], 0)
                    cm, clo, chi = pr(C_m[ni, :, si, vi, gi], 0)
                    bias_rows.append(dict(row_type=rt(n), name=n, calls_group=gcode, shape_constant=constant, person_call_term=call_term, datasets=D, rise_mean=float(rm),
                                          rise_lo=float(rlo), rise_hi=float(rhi), C_mean=float(cm), C_lo=float(clo), C_hi=float(chi), C_range_covers_zero=bool(clo <= 0 <= chi),
                                          rise_range_covers_zero=bool(rlo <= 0 <= rhi)))
    exp_idx = {(r["name"], r["calls_group"], r["shape_constant"], r["person_call_term"], r["bin"]): r for r in exp_rows}
    obs = observed_series(features, series_csv or g.OUT / "followup_G_series.csv", curves_csv or ROOT / "outputs/tables/exp2_curves.csv")
    ovs = []
    for n in names:
        for gcode in (0, 2, 3):
            o = obs.get((n, gcode))
            for vi, call_term in enumerate((False, True)):
                for b in range(B):
                    ec = exp_idx[(n, gcode, True, call_term, b)]
                    eb = exp_idx[(n, gcode, False, call_term, b)]
                    ob, olo, ohi = o[b] if o and b in o else (np.nan, np.nan, np.nan)
                    den = ec["expected_match"] - eb["expected_match"]
                    ovs.append(dict(row_type=rt(n), name=n, calls_group=gcode, person_call_term=call_term, bin=b, minute_start=3.0 * b, observed=ob, observed_lo=olo, observed_hi=ohi,
                                    expected_constant=ec["expected_match"], expected_constant_lo=ec["sim_lo"], expected_constant_hi=ec["sim_hi"], ratio_observed_to_constant=ob / ec["expected_match"],
                                    ratio_lo=olo / ec["expected_match"], ratio_hi=ohi / ec["expected_match"], expected_buildup=eb["expected_match"], expected_buildup_lo=eb["sim_lo"],
                                    expected_buildup_hi=eb["sim_hi"], ratio_observed_to_buildup=ob / eb["expected_match"],
                                    position_between_buildup_and_constant=(ob - eb["expected_match"]) / den if abs(den) > 1e-9 else np.nan))
    drift = []
    for gcode in (0, 2, 3):
        for vi, call_term in enumerate((False, True)):
            e = np.array([exp_idx[("all", gcode, True, call_term, b)]["expected_match"] for b in range(B)])
            drift.append(dict(calls_group=gcode, person_call_term=call_term, expected_constant_min_over_bins=float(e.min()), expected_constant_max_over_bins=float(e.max()),
                              expected_constant_range_over_bins=float(e.max() - e.min()), range_above_0_05=bool(e.max() - e.min() > 0.05)))
    g.write_csv(out / "followup_I_expected_match.csv", exp_rows)
    g.write_csv(out / "followup_I_observed_vs_expected.csv", ovs)
    g.write_csv(out / "followup_I_bias.csv", bias_rows)
    g.write_csv(out / "followup_I_constant_expectation_range.csv", drift)
    return sec
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["variances", "run"])
    ap.add_argument("--features", nargs="*", default=g.FEATURES)
    ap.add_argument("--datasets", type=int, default=N_DATASETS)
    ap.add_argument("--work", default=str(WORK))
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--chunk", type=int, default=CHUNK)
    a = ap.parse_args(argv)
    if os.environ.get("STUDY1_MAIN_RUN") != "1":
        sys.exit("set STUDY1_MAIN_RUN=1 (the main-cohort tables are read)")
    out, work = Path(a.out), Path(a.work)
    out.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    log = lambda s: print(time.strftime("%H:%M:%S"), s, flush=True)
    nw, mn = par.workers()
    if a.workers:
        nw = min(nw, a.workers)
    t0 = time.time()
    rows = variances(work)
    g.write_csv(out / "followup_I_variances.csv", rows)
    log("variances written: " + "; ".join(f"{r['feature']} person {r['var_person']:.3f}" for r in rows if not r["person_call_term"]))
    if a.mode == "variances":
        return
    run_simulations(work, a.features, a.datasets, a.chunk, nw, mn, log)
    sec = tables(work, out, a.features, a.datasets)
    g.add_manifest(out, dict(step="12h I planted pattern", datasets=a.datasets, workers=nw, seed=f"SeedSequence([{SEED0}, {CODE_I}, f, d])", runtime_seconds=round(time.time() - t0),
                             versions=g.versions_info(), code_hashes=g.code_hashes(("followup_i.py",)), label="added after the main results"))
    log("tables written")
if __name__ == "__main__":
    main()
