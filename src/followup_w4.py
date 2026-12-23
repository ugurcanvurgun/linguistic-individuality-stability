"""Follow-up W4 (research plan 16f, run as 17z): the headline clock-bin (G versions 0 and 4) and stretch-order (P versions 0 and 1) series re-reported
with the method W1 and W2 chose, M2p (model-based re-draws, percentile interval). The point fits and the 1,000 shuffles are those of the stored 17o
runs and are reused; only the re-draws change.
M2 on real data (17z point 3): union layout = every stretch any of the 16 features uses, rows ordered by side and stretch order. Per feature one pooled
REML fit (person, partner, conversation, person-call, a mean per bin) gives its components and bin means; a_b = point slope / mean point slope; phi,
tau, R_person, R_within from W0. New values for the 16 features jointly (followup_w2.generate, d = 0, a_pos = a); each feature keeps its own rows, is
z-scored, gets its own pattern recomputed and is refitted per bin with the series' design (G version 4 keeps its topic covariates). 17w: a fit at the
bound or one that raises gives a missing slope. Seeds SeedSequence([20270101, 104, series, 2, r]).
Usage: STUDY1_MAIN_RUN=1 OMP_NUM_THREADS=1 python src/followup_w4.py {validate|run|summarize} [--redraws N] [--work DIR] [--out DIR]
"""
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
SEED0, CODE, KIND = 20270101, 104, 2
OUT, WORK = g.OUT, ROOT / "data/derived/followup_w4"
BLOCK = 10
SERIES = {0: ("G", 0), 1: ("G", 4), 2: ("P", 0), 3: ("P", 1), 4: ("G", 40)}   # 4: W11b, topic components from content words only (17ae)
CONTENT_PCS = ROOT / "data/derived/followup_topic/pcs_main_candor_content.parquet"


EXTRA: dict = {}   # series added by later items (W9): s -> (name, spec, seed parts of the M2 draw)


def spec_of(s):
    if s in EXTRA:
        return EXTRA[s][1]
    name, v = SERIES[s]
    if (name, v) == ("G", 40):
        return g.make_spec(40, g.FEATURES, people="all", topic=True, topic_file=str(CONTENT_PCS))
    return g.make_spec(v, g.FEATURES) if name == "G" else fp.make_spec(v)


def runner_of(s):
    name = EXTRA[s][0] if s in EXTRA else SERIES[s][0]
    return (g.get_runner if name == "G" else fp.get_runner)(spec_of(s))


def stored_work(s):
    if s in EXTRA:
        return EXTRA[s][3]
    return g.WORK if SERIES[s][0] == "G" else fp.WORK


class M2:
    """The M2 world of one series: union layout, per-feature pooled fits, refit machinery."""
    def __init__(self, s):
        import crossed_reml as cr
        self.cr, self.s = cr, s
        self.R = R = runner_of(s)
        M = g.load_master(spec_of(s)["table"], spec_of(s).get("topic", False), spec_of(s).get("topic_file"))
        kcol = M["k"].to_numpy()
        self.name = EXTRA[s][0] if s in EXTRA else SERIES[s][0]
        if self.name == "P":
            self._init_full(M, kcol)
            return self._init_pooled(R)
        self.full = None
        attrs = {}
        for x in R.feats:   # build_w numbers calls, conversations and partners per feature table, so only person and bin are compared here
            for i, mi in enumerate(x.mi):
                a = (int(x.lp[i]), int(x.W["bin"][i]))
                if attrs.setdefault(int(mi), a) != a:
                    raise RuntimeError(f"row {mi} has a different person or bin in two features")
        mis = np.array(sorted(attrs))
        A = np.array([attrs[m] for m in mis])
        comp = lambda v: np.unique(v, return_inverse=True)[1]
        conv = comp(M["conv"].to_numpy()[mis]); partner = comp(M["partner"].to_numpy().astype(str)[mis])
        call = comp(np.char.add(M["person"].to_numpy().astype(str)[mis], "|" + M["conv"].to_numpy().astype(str)[mis]))
        o = np.lexsort((kcol[mis], call))
        self.mis = mis[o]
        self.L = dict(person=A[o, 0], partner=partner[o], conv=conv[o], call=call[o], pos=A[o, 1] + 1, n_people=int(R.n))
        pos_of = {int(m): i for i, m in enumerate(self.mis)}
        self.idx = [np.array([pos_of[int(m)] for m in x.mi]) for x in R.feats]
        self._init_pooled(R)

    def _init_pooled(self, R):
        import crossed_reml as cr
        inp = w2.inputs()
        if list(inp["features"]) != list(R.features):
            raise RuntimeError("feature order of W0 and the series differ")
        self.phi, self.tau, self.Rp, self.Rw = inp["phi"], inp["tau"], inp["R_person"], inp["R_within"]
        self.comp, self.m, self.a, self.pooled_bound = [], [], [], 0
        for j, x in enumerate(R.feats):
            X = np.column_stack([(x.W["bin"] == b).astype(float) for b in range(R.B)])
            f = cr.Crossed(X, [x.lp, x.W["partner"], x.W["conv"], x.W["call"]]).fit(x.y)
            self.pooled_bound += bool(f.get("at_bound"))
            self.comp.append(dict(var_person=f["var"][0], var_partner=f["var"][1], var_conversation=f["var"][2], var_person_call=f["var"][3],
                                  var_residual=f["sigma2"]))
            self.m.append(np.asarray(f["beta"], float))
            b = x.beta
            self.a.append(b / np.nanmean(b) if np.isfinite(b).all() else np.ones(R.B))

    def _init_full(self, M, kcol):
        """17al: for a stretch-order series the own pattern uses every G stretch of the person in other calls, so the world draws values for all of
        them (stretches beyond position 6 take the position-6 mean and weight) and the refit uses the positions 1 to 6."""
        R, spec = self.R, spec_of(self.s)
        minp, mb, npos = spec.get("minp", g.MIN_PEOPLE), spec.get("max_bin", g.MAX_BIN), spec.get("npos", fp.NPOS)
        vidx = np.cumsum(R.mask) - 1
        posm = M["pos"].to_numpy()
        self.full = []
        allmi = set()
        for x in R.feats:
            Pf = fp.position_prep(M, x.f, minp, mb, npos)
            keep = R.mask[Pf["gp"]]
            Wf = {k: (v[keep] if isinstance(v, np.ndarray) and v.ndim == 1 and v.size == keep.size else v) for k, v in Pf["W"].items()}
            mi_f = Pf["mi"][keep]
            at = {int(m): i for i, m in enumerate(mi_f)}
            fit_idx = np.array([at[int(m)] for m in x.mi])
            self.full.append(dict(W=Wf, mi=mi_f, fit_idx=fit_idx))
            allmi |= set(int(m) for m in mi_f)
        mis = np.array(sorted(allmi))
        comp = lambda v: np.unique(v, return_inverse=True)[1]
        person = vidx[M["_pid"].to_numpy()[mis]]
        conv = comp(M["conv"].to_numpy()[mis]); partner = comp(M["partner"].to_numpy().astype(str)[mis])
        call = comp(np.char.add(M["person"].to_numpy().astype(str)[mis], "|" + M["conv"].to_numpy().astype(str)[mis]))
        o = np.lexsort((kcol[mis], call))
        self.mis = mis[o]
        self.L = dict(person=person[o], partner=partner[o], conv=conv[o], call=call[o], pos=np.minimum(posm[mis][o], R.B), n_people=int(R.n))
        pos_of = {int(m): i for i, m in enumerate(self.mis)}
        for F in self.full:
            F["idx"] = np.array([pos_of[int(m)] for m in F["mi"]])
        self.idx = None

    def values(self, V):
        """Per feature (values, own pattern) of the fit rows in the feature's order, from drawn values V of the union layout."""
        out = []
        for j, x in enumerate(self.R.feats):
            if self.full is None:
                y = V[j, self.idx[j]]; y = (y - y.mean()) / y.std()
                out.append((y, e2.patterns(x.W, y)[0]))
            else:
                F = self.full[j]
                y = V[j, F["idx"]]; y = (y - y.mean()) / y.std()
                own = e2.patterns(F["W"], y)[0]
                out.append((y[F["fit_idx"]], own[F["fit_idx"]]))
        return out

    def refit(self, j, y, own=None):
        """Per-bin slopes and standard errors of feature j for new values y (rows in the feature's order); own pattern recomputed unless given."""
        x = self.R.feats[j]
        if own is None:
            own = e2.patterns(x.W, y)[0]
        beta, se, nb, nf = np.full(x.B, np.nan), np.full(x.B, np.nan), 0, 0
        for b, (r, t) in enumerate(zip(x.rows, x.th)):
            r = r[np.isfinite(own[r])]
            if r.size < 10:
                continue
            X = np.column_stack([np.ones(r.size), own[r]] + ([] if x.cov is None else [x.cov[r]]))
            try:
                f = self.cr.Crossed(X, x.facs(r)).fit(y[r], start=t)
            except (TypeError, np.linalg.LinAlgError):
                nf += 1; continue
            if f.get("at_bound"):
                nb += 1; continue
            beta[b], se[b] = f["beta"][1], f["se"][1]
        return beta, se, nb, nf

    def draw(self, r):
        parts = EXTRA[self.s][2](r) if self.s in EXTRA else [SEED0, CODE, self.s, KIND, r]
        rng = np.random.default_rng(np.random.SeedSequence(parts))
        V = w2.generate(rng, self.L, self.comp, self.phi, self.tau, 0.0, self.m, self.Rp, self.Rw, a_pos=self.a)
        nfeat, B = len(self.R.feats), self.R.B
        beta, rise, nb, nf = np.full((nfeat, B), np.nan), np.full(nfeat, np.nan), np.zeros(nfeat, int), np.zeros(nfeat, int)
        for j, (y, own) in enumerate(self.values(V)):
            b, se, nb[j], nf[j] = self.refit(j, y, own)
            beta[j] = b
            if np.isfinite(b).all():
                rise[j] = e2.plateau_rise(b, se)[1]
        return beta, rise, nb, nf


_C: dict = {}
def chunk_path(work, s, r0):
    return Path(work) / f"w4_s{s}_r{r0:04d}.npz"
def task(t):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    s, r0, r1, work = t
    p = chunk_path(work, s, r0)
    if p.exists():
        return str(p)
    if _C.get("s") != s:
        _C.clear(); _C.update(s=s, w=M2(s))
    W = _C["w"]
    t0 = time.time()
    out = [W.draw(r) for r in range(r0, r1)]
    tmp = p.with_suffix(".tmp.npz")
    np.savez(tmp, beta=np.array([o[0] for o in out]), rise=np.array([o[1] for o in out]), bound=np.array([o[2] for o in out]),
             failed=np.array([o[3] for o in out]), pooled_bound=W.pooled_bound, seconds=time.time() - t0)
    os.replace(tmp, p)
    return str(p)
def load(s, n, work):
    files = [chunk_path(work, s, r0) for r0 in range(0, n, BLOCK)]
    miss = [f for f in files if not f.exists()]
    if miss:
        raise RuntimeError(f"{len(miss)} W4 chunks of series {s} are missing")
    P = [np.load(f) for f in files]
    cat = lambda k: np.concatenate([q[k] for q in P])[:n]
    return dict(beta=cat("beta"), rise=cat("rise"), bound=cat("bound"), failed=cat("failed"), pooled_bound=int(P[0]["pooled_bound"]),
                seconds=float(sum(q["seconds"] for q in P)))


def tables_for(s, n, work):
    """(ratio/contrast rows, series rows, count rows) of one series with the M2 draws as the re-draws; point and shuffles from the stored run."""
    spec, R = spec_of(s), runner_of(s)
    point = R.point()
    sh = g.load_reps(spec, 1, 1000, stored_work(s))
    D = load(s, n, work)
    boot = (D["beta"], D["rise"])
    counts = dict(people=[x.people_bin for x in R.feats], stretches=[x.stretches_bin for x in R.feats])
    name, v = SERIES[s]
    if name == "G":
        rr = g.summarize(R.features, point, (sh[0], sh[1]), boot, {0.0: 0}, 1, v)
        sr = g.series_rows(R.features, point, (sh[0], sh[1]), boot, counts, v, [3.0 * b for b in range(R.B)])
    else:
        rr = fp.drop_rise(g.summarize(R.features, point, (sh[0], sh[1]), boot, {1: 0}, 1, v))
        sr = fp.drop_rise(g.series_rows(R.features, point, (sh[0], sh[1]), boot, counts, v, list(range(1, R.B + 1))))
    for r in rr + sr:
        r.update(series=f"{name}{v}", method="M2p")
    cr_ = [dict(series=f"{name}{v}", feature=f, fits_at_bound=int(D["bound"][:, i].sum()), failed_fits=int(D["failed"][:, i].sum()),
                redraws_with_a_missing_bin=int((~np.isfinite(D["beta"][:, i, :])).any(axis=1).sum()), redraws=n,
                pooled_fits_at_bound_in_series=D["pooled_bound"], seconds_total=round(D["seconds"])) for i, f in enumerate(R.features)]
    return rr, sr, cr_


def stored_rows(s):
    name, v = SERIES[s]
    f = OUT / f"followup_{name}_ratio_contrast.csv"
    return [r for r in csv.DictReader(open(f)) if int(r["version"]) == v]


KEYC = ("row_type", "name")
def validation(s, rr):
    """17z point 6: point values and shuffle p of every row equal the stored table to 1e-6."""
    old = {(r["row_type"], r["name"]): r for r in stored_rows(s)}
    out = []
    for r in rr:
        o = old.get((r["row_type"], r["name"]))
        if o is None:
            out.append(dict(series=r["series"], row_type=r["row_type"], name=r["name"], check="row_present", max_abs_diff=None, ok=False)); continue
        d = max(abs(float(r[k]) - float(o[k])) for k in ("beta_first", "later_level", "contrast_C", "C_p_shuffle") if o[k] not in ("", "nan"))
        out.append(dict(series=r["series"], row_type=r["row_type"], name=r["name"], check="point_and_shuffle_p", max_abs_diff=d, ok=bool(d <= 1e-6)))
    return out


def compare(s, rr):
    old = {(r["row_type"], r["name"]): r for r in stored_rows(s)}
    out = []
    for r in rr:
        o = old[(r["row_type"], r["name"])]
        row = dict(series=r["series"], row_type=r["row_type"], name=r["name"])
        moved = False
        for k in ("C_lo", "C_hi", "ratio_lo", "ratio_hi"):
            a = float(o[k]) if o[k] not in ("", "nan") else np.nan
            b = float(r[k]) if r[k] is not None else np.nan
            row[k + "_earlier"], row[k + "_M2p"] = a, b
            moved |= bool(np.isfinite(a) and np.isfinite(b) and abs(a - b) > 0.02)
        for k in ("buildup_claimed", "ratio_lo_at_least_0_90"):
            row[k + "_earlier"], row[k + "_M2p"] = o[k] == "True", bool(r[k])
        row["an_end_moved_more_than_0_02"] = moved
        out.append(row)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["validate", "run", "summarize"])
    ap.add_argument("--series", type=int, nargs="*", default=[0, 1, 2, 3])
    ap.add_argument("--redraws", type=int, default=1000)
    ap.add_argument("--work", default=str(WORK))
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args(argv)
    if os.environ.get("STUDY1_MAIN_RUN") != "1":
        sys.exit("set STUDY1_MAIN_RUN=1 (the main-cohort tables are read)")
    work, out = Path(a.work), Path(a.out)
    work.mkdir(parents=True, exist_ok=True)
    log = lambda m: print(time.strftime("%H:%M:%S"), m, flush=True)
    if a.mode in ("validate", "run"):
        tasks = [(s, r0, min(r0 + BLOCK, a.redraws), str(work)) for s in a.series for r0 in range(0, a.redraws, BLOCK)
                 if not chunk_path(work, s, r0).exists()]
        nw, mn = par.workers()
        log(f"W4 chunks to run: {len(tasks)} (workers {nw})")
        done, t0 = 0, time.time()
        if nw <= 1 or len(tasks) <= 1:
            for t in tasks:
                task(t); done += 1; log(f"W4 chunks: {done}/{len(tasks)}")
        else:
            with mp.get_context("spawn").Pool(nw) as pool:
                for _ in pool.imap_unordered(task, par.guarded(iter(tasks), mn), chunksize=1):
                    done += 1
                    if done % 10 == 0 or done == len(tasks):
                        log(f"W4 chunks: {done}/{len(tasks)} elapsed {time.time() - t0:.0f}s")
    if a.mode in ("validate", "summarize"):
        rr, sr, cr_, val, cmp_ = [], [], [], [], []
        for s in a.series:
            r1, r2, r3 = tables_for(s, a.redraws, work)
            rr += r1; sr += r2; cr_ += r3; val += validation(s, r1)
        bad = [v for v in val if not v["ok"]]
        g.write_csv(out / ("followup_W4_validation.csv" if a.mode == "summarize" else "followup_W4_validation_test.csv"), val)
        log(f"validation: {len(val) - len(bad)}/{len(val)} rows ok")
        if bad:
            sys.exit("W4 validation failed: point or shuffle p differs from the stored table (17z point 6); nothing else is written")
        if a.mode == "summarize":
            for s in a.series:
                cmp_ += compare(s, [r for r in rr if r["series"] == "%s%d" % SERIES[s]])
            g.write_csv(out / "followup_W4_ratio_contrast.csv", rr)
            g.write_csv(out / "followup_W4_series.csv", sr)
            g.write_csv(out / "followup_W4_counts.csv", cr_)
            g.write_csv(out / "followup_W4_compare.csv", cmp_)
            for r in rr:
                if r["row_type"] == "mean_over_features":
                    log(f"{r['series']}: C {r['contrast_C']:.4f} [{r['C_lo']:.4f}, {r['C_hi']:.4f}] ratio {r['ratio']:.4f} [{r['ratio_lo']:.4f}, {r['ratio_hi']:.4f}] "
                        f"buildup {r['buildup_claimed']} 0.90 rule {r['ratio_lo_at_least_0_90']}")


if __name__ == "__main__":
    main()
