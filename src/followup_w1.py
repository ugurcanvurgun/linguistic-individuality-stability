"""Follow-up W1 (research plan 16b, amended by 17p, 17w; added after the main run, after review). Validation of the stretch-order estimator by
simulation: one series, invented values on the real stretch-order layout, three re-draw schemes (M0, M1, M2), two interval types, method-choice rules.
No real feature value and no text is read: the layout (people, partners, conversations, sides, positions) comes from the i_rate table of follow-up P.

Generator (16b; inputs fixed in the 16o entry of 18 Dec 2026, read from followup_W0_inputs.csv):
  value(row) = m_p + a_p(person) x person + partner + conversation + person-call + e(row), components = the W0 medians rescaled to total 1.
  a_1 = 1 - d (s9, s10: 1 - d_i, d_i normal, mean 0 or 0.10, sd 0.10, one draw per person and dataset), a_p = 1 for p >= 2.
  e: speaker noisiness in every setting: sd of person i = s0 x exp(tau z_i), z_i standard normal, s0 = sqrt(var_residual x exp(-2 tau^2)) so that the
     mean residual variance equals var_residual; with serial dependence AR(1) along the positions of a side, coefficient phi, variance preserved
     (e_1 = s_i u_1, e_p = phi e_{p-1} + sqrt(1 - phi^2) s_i u_p).
  m_p = 0 (flat) or the W0 position means (changing means).
Estimator (as follow-up P): values z-scored over the dataset; own pattern = mean of the person's values in the other sides (exp2_minutes.patterns); one
  exact-REML fit per position with intercepts for person, partner, conversation; slope of the own pattern. First slope = position 1; later level = mean of
  positions 2 to 6; C = later - first; ratio = first / later (defined only if the later level is above 0.10 in at least 97.5% of the finite re-draws).
Replicates per dataset: 200 within-side shuffles of the values (keys permute the positions of a side; own pattern unchanged), then 300 re-draws for each of
  M0 (people with replacement; extra copies get fresh partner codes, keep conversation codes), M1 (as M0, extra copies also get fresh conversation codes),
  M2 (model-based: one pooled REML fit of all positions with person, partner, conversation, person-call intercepts and a mean per position; a_p =
  point slope_p / mean of the 6 point slopes; new values on the original layout with the fitted components, the fitted position means, and the planted
  phi and tau where the setting has them (noisiness always, AR(1) only with serial dependence); own pattern rebuilt; 6 position fits).
  Interval types: percentile (2.5, 97.5) and basic (2 x point - percentiles) from the same draws: methods M0p, M0b, M1p, M1b, M2p, M2b.
Failed fits (17w): a fit that raises, or whose scale is at the upper bound (Crossed.fit at_bound), gives a missing slope; a replicate with a missing slope
  in any position is missing for C and the ratio. Counts are kept per dataset.
Truth (16b): mean of the point slopes over 50 datasets on the layout replicated 10 times with new labels (6,880 people), 6 position fits each.
Seeds: SeedSequence([20270101, 101, setting, dataset, role]); role 0 data; 1..200 shuffles; 201..500 M0; 501..800 M1; 801..1100 M2. Truth datasets:
  dataset 1000 + j, role 0, j = 0..49. One generator per replicate, so results do not depend on the number of workers.
Settings: 0 flat, 1 d=0.05, 2 d=0.10; 3, 4, 5 as 0, 1, 2 with serial dependence; 6 changing means; 7 changing means and serial dependence;
  9 and 10 (17p) speaker-specific shortfall, mean 0 and 0.10, sd 0.10, serial dependence, flat means. (8 is the nonmonotonic setting of 17e(c), run
  after the method entry, not here.)
Validation (16b): (1) reproduction: the same estimator in clock-bin mode, with the follow-up S generator and seeds (code 83), reproduces beta_first,
  later level, C and the M0 percentile interval ends of datasets 0 of S settings 0 and 2 (the S checkpoint files, full precision) to 1e-6, with the
  17w rule off (S did not apply it). (2) at s0 and s3 the 6 mean point slopes over the datasets agree within 3 standard errors, and the mean shuffled slope
  at each position lies within 3 standard errors of the mean point slope. A failure stops the item.
Modes   validate | run | truth | summarize      (run and truth are resumable: one file per dataset under data/derived/followup_w1/)
Usage   STUDY1_MAIN_RUN=1 OMP_NUM_THREADS=1 python src/followup_w1.py validate
        STUDY1_MAIN_RUN=1 OMP_NUM_THREADS=1 python src/followup_w1.py run [--settings 0 1 ...] [--datasets N] [--shuffles N] [--redraws N] [--workers N]
"""
from __future__ import annotations
import argparse, csv, json, multiprocessing as mp, os, sys, time
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import par  # noqa: E402
import exp2_minutes as e2  # noqa: E402
SEED0, CODE = 20270101, 101
OUT = ROOT / "outputs/tables/followups"
WORK = ROOT / "data/derived/followup_w1"
NPOS = 6
SETTINGS = {0: dict(d=0.0, ar=False, means=False), 1: dict(d=0.05, ar=False, means=False), 2: dict(d=0.10, ar=False, means=False),
            3: dict(d=0.0, ar=True, means=False), 4: dict(d=0.05, ar=True, means=False), 5: dict(d=0.10, ar=True, means=False),
            6: dict(d=0.0, ar=False, means=True), 7: dict(d=0.0, ar=True, means=True),
            9: dict(d=0.0, ar=True, means=False, d_sd=0.10), 10: dict(d=0.10, ar=True, means=False, d_sd=0.10),
            # 17ad: per-position weights (s8 nonmonotonic, 17e(c); s11 ramp, 16b extension), run with the schemes W1 left
            8: dict(d=0.0, ar=True, means=False, a=(0.90, 1.00, 1.00, 0.95, 0.90, 0.90), schemes=("M1", "M2")),
            11: dict(d=0.0, ar=True, means=False, a=(0.900, 0.925, 0.950, 0.975, 1.000, 1.000), schemes=("M1", "M2"))}
ROLE_SH, ROLE_M = 1, {"M0": 201, "M1": 501, "M2": 801}
def rng_for(setting, dataset, role, code=CODE):
    return np.random.default_rng(np.random.SeedSequence([SEED0, code, setting, dataset, role]))
# ------------------------------------------------------------------------------------------------ inputs and layout
def w0_inputs(path=OUT / "followup_W0_inputs.csv"):
    r = list(csv.DictReader(open(path)))
    g = lambda q, pos: float([x for x in r if x["feature"] == "all" and x["quantity"] == q and x["position"] == pos][0]["value"])
    comp = {k: g(k, "w1_component_rescaled") for k in ("var_person", "var_partner", "var_conversation", "var_person_call", "var_residual")}
    return dict(comp=comp, phi=g("phi", "median_over_features"), tau=g("tau", "median_over_features"),
                m=np.array([g("position_mean_fitted", str(p)) for p in range(1, NPOS + 1)]))
def stretch_layout():
    """The i_rate stretch-order table of follow-up P (rows the estimator uses): person 0..n-1, partner code, conversation, side, position 1..6."""
    import followup_g as g
    import followup_p as fp
    M = g.load_master()
    P = fp.position_prep(M, "i_rate")
    W, ok = P["W"], P["ok"]
    L = dict(person=W["person"][ok], partner=W["partner"][ok], conv=W["conv"][ok], call=W["call"][ok], pos=W["bin"][ok] + 1)
    return compact(L)
def compact(L):
    """Renumber every factor 0..k-1 and sort rows by (side, position); keep the person count."""
    out = {k: np.unique(v, return_inverse=True)[1] for k, v in L.items() if k != "pos"}
    out["pos"] = np.asarray(L["pos"])
    o = np.lexsort((out["pos"], out["call"]))
    out = {k: v[o] for k, v in out.items()}
    out["n_people"] = int(out["person"].max()) + 1
    return out
def replicate(L, times):
    """The layout replicated `times` times with new labels for every factor (truth layout of 16b)."""
    sizes = {k: int(L[k].max()) + 1 for k in ("person", "partner", "conv", "call")}
    R = {k: np.concatenate([L[k] + j * sizes[k] for j in range(times)]) for k in sizes}
    R["pos"] = np.tile(L["pos"], times)
    return compact(R)
def as_windows(L):
    """Window dict for exp2_minutes.patterns / shuffle_within_calls (bin = position - 1)."""
    return dict(person=L["person"], call=L["call"], conv=L["conv"], partner=L["partner"], bin=L["pos"] - 1, n_people=L["n_people"],
                n_calls=int(L["call"].max()) + 1, n_bins=NPOS)
# ------------------------------------------------------------------------------------------------ generator
def generate(rng, L, comp, phi, tau, d, ar, m=None, d_sd=0.0, a_pos=None):
    """One dataset of invented values on layout L (header). a_pos: per-position weights (M2); else a_1 = 1 - d (or 1 - d_i), a_p = 1."""
    n, P = L["person"].size, L["n_people"]
    zp = rng.standard_normal(P)
    zq = rng.standard_normal(int(L["partner"].max()) + 1)
    zc = rng.standard_normal(int(L["conv"].max()) + 1)
    zk = rng.standard_normal(int(L["call"].max()) + 1)
    zs_ = rng.standard_normal(P)
    u = rng.standard_normal(n)
    di = rng.normal(d, d_sd, P) if d_sd > 0 else None
    if a_pos is not None:
        a = np.asarray(a_pos)[L["pos"] - 1]
    else:
        first = (L["pos"] == 1)
        a = np.ones(n)
        a[first] = 1.0 - (di[L["person"][first]] if di is not None else d)
    s = np.sqrt(comp["var_residual"] * np.exp(-2 * tau ** 2)) * np.exp(tau * zs_)[L["person"]]
    e = s * u
    if ar:  # rows are sorted by (side, position): AR(1) along each side, variance preserved
        same = np.r_[False, L["call"][1:] == L["call"][:-1]]
        c = np.sqrt(1 - phi ** 2)
        for i in np.where(same)[0]:
            e[i] = phi * e[i - 1] + c * s[i] * u[i]
    y = (a * np.sqrt(comp["var_person"]) * zp[L["person"]] + np.sqrt(comp["var_partner"]) * zq[L["partner"]]
         + np.sqrt(comp["var_conversation"]) * zc[L["conv"]] + np.sqrt(comp["var_person_call"]) * zk[L["call"]] + e)
    if m is not None:
        y = y + np.asarray(m)[L["pos"] - 1]
    return y
# ------------------------------------------------------------------------------------------------ estimator
class Est:
    """Point, shuffle and re-draw fits of one dataset on window dict Wd (bins = positions or clock bins). y is used as given (z-scored by the caller)."""
    def __init__(self, Wd, y, rule_bound=True):
        import crossed_reml as cr
        self.cr, self.rule = cr, rule_bound
        own = e2.patterns(Wd, y)[0]
        ok = np.isfinite(own)
        self.W = {k: (v[ok] if isinstance(v, np.ndarray) and v.ndim == 1 and v.size == ok.size else v) for k, v in Wd.items()}
        self.y, self.own = y[ok], own[ok]
        self.B, self.P = self.W["n_bins"], self.W["n_people"]
        self.rows = [np.where(self.W["bin"] == b)[0] for b in range(self.B)]
        self.designs = [cr.Crossed(self.X(r), self.facs(r)) for r in self.rows]
        fits = [D.fit(self.y[r]) for D, r in zip(self.designs, self.rows)]
        self.th = [f["theta"] for f in fits]
        self.beta = np.array([self._b(f) for f in fits])
        self.bound_point = sum(bool(f.get("at_bound")) for f in fits)
        self.prow = [np.argsort(self.W["person"][r], kind="stable") for r in self.rows]
        self.pst = [np.searchsorted(self.W["person"][r][o], np.arange(self.P)) for r, o in zip(self.rows, self.prow)]
        self.pln = [np.bincount(self.W["person"][r], minlength=self.P) for r in self.rows]
        self.qmax = int(self.W["partner"].max()) + 1
        self.cmax = int(self.W["conv"].max()) + 1
    def X(self, r, own=None):
        return np.column_stack([np.ones(r.size), (self.own if own is None else own)[r]])
    def facs(self, r):
        return [self.W["person"][r], self.W["partner"][r], self.W["conv"][r]]
    def _b(self, f):
        return np.nan if (self.rule and f.get("at_bound")) else f["beta"][1]
    def shuffled(self, rng):
        ys = e2.shuffle_within_calls(self.W, self.y, rng)
        out, nb = np.empty(self.B), 0
        for b, (D, r, t) in enumerate(zip(self.designs, self.rows, self.th)):
            f = D.fit(ys[r], start=t); out[b] = self._b(f); nb += bool(f.get("at_bound"))
        return out, nb
    def redrawn(self, rng, scheme):
        """M0 or M1 re-draw of people (exactly the follow-up S / G loop for M0)."""
        pick = rng.integers(0, self.P, self.P)
        copy = e2.copy_number(pick, self.P)
        out, nb, nf = np.full(self.B, np.nan), 0, 0
        for b, (r, o, st, ln, t) in enumerate(zip(self.rows, self.prow, self.pst, self.pln, self.th)):
            lens = ln[pick]; tot = lens.sum()
            if tot < 10:
                continue
            idx = r[o][np.repeat(st[pick], lens) + (np.arange(tot) - np.repeat(np.cumsum(lens) - lens, lens))]
            newp = np.repeat(np.arange(self.P), lens)
            cp = np.repeat(copy, lens)
            newq = self.W["partner"][idx] + cp * self.qmax
            newc = self.W["conv"][idx] + (cp * self.cmax if scheme == "M1" else 0)
            try:
                f = self.cr.Crossed(self.X(idx), [newp, newq, newc]).fit(self.y[idx], start=t)
            except (TypeError, np.linalg.LinAlgError):
                nf += 1; continue
            out[b] = self._b(f); nb += bool(f.get("at_bound"))
        return out, nb, nf
# ------------------------------------------------------------------------------------------------ one dataset
def zs(v):
    return (v - v.mean()) / v.std()
def m2_setup(L, y, beta_pt):
    """M2: pooled REML of all positions (person, partner, conversation, person-call, a mean per position); a_p from the point slopes."""
    import crossed_reml as cr
    X = np.column_stack([(L["pos"] == p).astype(float) for p in range(1, NPOS + 1)])
    f = cr.Crossed(X, [L["person"], L["partner"], L["conv"], L["call"]]).fit(y)
    comp = dict(var_person=f["var"][0], var_partner=f["var"][1], var_conversation=f["var"][2], var_person_call=f["var"][3], var_residual=f["sigma2"])
    a = beta_pt / np.nanmean(beta_pt) if np.isfinite(beta_pt).all() else np.ones(NPOS)
    return dict(comp=comp, m=f["beta"], a=a, at_bound=bool(f.get("at_bound")))
def dataset(setting, k, L, inp, n_sh, n_rd, schemes=("M0", "M1", "M2")):
    S = SETTINGS[setting]
    y = zs(generate(rng_for(setting, k, 0), L, inp["comp"], inp["phi"], inp["tau"], S["d"], S["ar"], inp["m"] if S["means"] else None,
                    S.get("d_sd", 0.0), a_pos=S.get("a")))
    schemes = S.get("schemes", schemes)
    Wd = as_windows(L)
    E = Est(Wd, y)
    res = dict(point=E.beta, bound_point=E.bound_point)
    sh = [E.shuffled(rng_for(setting, k, ROLE_SH + j)) for j in range(n_sh)]
    res["shuffle"] = np.array([s[0] for s in sh]); res["bound_shuffle"] = int(sum(s[1] for s in sh))
    for sc in schemes:
        if sc in ("M0", "M1"):
            rd = [E.redrawn(rng_for(setting, k, ROLE_M[sc] + j), sc) for j in range(n_rd)]
            res[sc] = np.array([r[0] for r in rd]); res["bound_" + sc] = int(sum(r[1] for r in rd)); res["failed_" + sc] = int(sum(r[2] for r in rd))
        else:
            ms = m2_setup(L, y, E.beta)
            res["m2_pooled_at_bound"] = ms["at_bound"]
            draws, nb = [], 0
            for j in range(n_rd):
                g2 = rng_for(setting, k, ROLE_M["M2"] + j)
                y2 = zs(generate(g2, L, ms["comp"], inp["phi"], inp["tau"], 0.0, S["ar"], ms["m"], 0.0, a_pos=ms["a"]))
                E2 = Est(Wd, y2)
                draws.append(E2.beta); nb += E2.bound_point
            res["M2"] = np.array(draws); res["bound_M2"] = nb; res["failed_M2"] = 0
    return res
# ------------------------------------------------------------------------------------------------ files, workers
def path_ds(work, setting, k):
    return Path(work) / f"ds_s{setting:02d}_{k:04d}.npz"
_G: dict = {}
def _init(L, inp, n_sh, n_rd):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    _G.update(L=L, inp=inp, n_sh=n_sh, n_rd=n_rd)
def task(t):
    setting, k, work = t
    p = path_ds(work, setting, k)
    if p.exists():
        return str(p), 0.0
    t0 = time.time()
    r = dataset(setting, k, _G["L"], _G["inp"], _G["n_sh"], _G["n_rd"])
    tmp = p.with_suffix(".tmp.npz")
    np.savez(tmp, seconds=time.time() - t0, **{k2: np.asarray(v) for k2, v in r.items()})
    os.replace(tmp, p)
    return str(p), time.time() - t0
def truth_task(t):
    setting, j, work = t
    p = Path(work) / f"truth_s{setting:02d}_{j:03d}.npz"
    if p.exists():
        return str(p), 0.0
    t0 = time.time()
    S, inp, L10 = SETTINGS[setting], _G["inp"], _G["L10"]
    y = zs(generate(rng_for(setting, 1000 + j, 0), L10, inp["comp"], inp["phi"], inp["tau"], S["d"], S["ar"], inp["m"] if S["means"] else None,
                    S.get("d_sd", 0.0), a_pos=S.get("a")))
    E = Est(as_windows(L10), y)
    tmp = p.with_suffix(".tmp.npz"); np.savez(tmp, point=E.beta, bound_point=E.bound_point, seconds=time.time() - t0); os.replace(tmp, p)
    return str(p), time.time() - t0
def _init_truth(L10, inp):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    _G.update(L10=L10, inp=inp)
def pool_run(fn, tasks, nw, init, initargs, work, total, label):
    """Run tasks (resumable), pausing while free memory is low or swap grew more than 5 GB (17j); writes run_status.json."""
    work = Path(work); work.mkdir(parents=True, exist_ok=True)
    nw0, mn = par.workers()
    base_swap, t0, done = par.swap_used_gb(), time.time(), 0
    def status(state):
        (work / "run_status.json").write_text(json.dumps(dict(label=label, state=state, done=done, todo=len(tasks), total=total,
                                                              elapsed_s=round(time.time() - t0), eta_s=round((time.time() - t0) / max(done, 1) * (len(tasks) - done)),
                                                              free_gb=round(par.free_gb(), 1), swap_gb=round(par.swap_used_gb(), 2),
                                                              swap_at_start_gb=round(base_swap, 2), updated=time.strftime("%Y-%m-%d %H:%M:%S")), indent=1))
    def gated():
        for t in tasks:
            while par.free_gb() < mn or par.swap_used_gb() - base_swap > 5.0:
                status("paused"); time.sleep(30)
            yield t
    status("running")
    if nw <= 1:
        init(*initargs)
        for t in gated():
            fn(t); done += 1; status("running")
    else:
        with mp.get_context("spawn").Pool(nw, initializer=init, initargs=initargs) as pool:
            for _ in pool.imap_unordered(fn, gated(), chunksize=1):
                done += 1; status("running")
                if done % 10 == 0 or done == len(tasks):
                    print(time.strftime("%H:%M:%S"), f"{label}: {done}/{len(tasks)}", flush=True)
    status("finished")
if __name__ == "__main__":
    import followup_w1_rules as _rules   # command line, summaries and rules live in followup_w1_rules.py
    _rules.main()
