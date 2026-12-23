"""Follow-up W2 (research plan 16c, with 17w; method entry of 19 Dec 2026: schemes M2 and M1). Validation of the stretch-order estimator for the
16-feature headline: joint simulation of the 16 features with their measured components, correlations, serial dependence and speaker noisiness.
Invented values only, on the real stretch-order layout (the union layout = the i_rate table of follow-up P; um_ratio and speech_rate keep their real
missing stretches).

Generator (16c; inputs of the 16o W0 entry, per feature from followup_W0_inputs.csv, correlations from followup_W0_correlations.csv):
  value(row, f) = m_{p,f} + a_p x person_f + partner_f + conversation_f + person-call_f + e_f, components = the W0 per-feature values.
  Person effects across features: correlation R_person; partner, conversation, person-call effects and the residual innovations: R_within.
  a_1 = 1 - d for every feature (d = 0 or 0.10), a_p = 1 otherwise. Residual of person i in feature f: sd = s0_f x exp(tau_f z_if) (z independent
  across people and features), AR(1) along the positions of a side with phi_f (variance preserved). Position means as measured (changing means).
  With one feature, identity correlations and the W1 inputs, the draws are those of followup_w1.generate (same order of random numbers): validation 3.
Estimator: per feature as follow-up P / W1 (values z-scored per feature over its rows; own pattern; one REML fit per position). One set of shuffle keys
  per shuffle replicate shared by all features (keys per row of the union layout; positions permuted within a side in key order); one draw of people per
  re-draw replicate shared by all features (M1: copies get fresh partner and conversation codes). M2: per dataset and feature one pooled REML fit (person,
  partner, conversation, person-call, a mean per position); new values from the joint generator with the fitted components and position means, a_p,f =
  point slope / mean point slope of that feature, and the planted R_person, R_within, phi_f, tau_f (the generator is told the structure, as in 16b).
Failed fits (17w): an error or a scale at the bound gives a missing slope; the 16-feature mean of a replicate is missing if any feature is missing.
Quantities: the 16-feature mean slope per position (mean of the 16 slopes), its first slope, later level, C and ratio, as W1; families and features
  descriptive. Rules J1 to J6 of 16c.
Seeds: SeedSequence([20270101, 102, setting, dataset, role]); role 0 data, 1..200 shuffles, 501..800 M1, 801..1100 M2 (W1 roles). Truth: dataset 1000+j.
Chunks: (setting, dataset, kind, block of 50 replicates); kind 0 point (+ the correlation check), 1 shuffles, 2 M1, 3 M2. Resumable, worker-independent.
Usage: STUDY1_MAIN_RUN=1 OMP_NUM_THREADS=1 python src/followup_w2.py {validate|run|truth|summarize}
"""
from __future__ import annotations
import argparse, csv, json, math, os, sys, time
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import followup_w1 as w1  # noqa: E402
import exp2_minutes as e2  # noqa: E402
CODE = 102
OUT, WORK = w1.OUT, ROOT / "data/derived/followup_w2"
SETTINGS = {0: 0.0, 1: 0.10}
NPOS, BLOCK = 6, 50
SCHEMES = {2: "M1", 3: "M2"}
ROLE0 = {1: 1, 2: 501, 3: 801}
COMP = ("var_person", "var_partner", "var_conversation", "var_person_call", "var_residual")
def rng_for(s, k, role):
    return w1.rng_for(s, k, role, code=CODE)
# ------------------------------------------------------------------------------------------------ inputs and layout
def inputs():
    import followup_g as g
    rows = list(csv.DictReader(open(OUT / "followup_W0_inputs.csv")))
    F = list(g.FEATURES)
    val = lambda f, q, pos="all_positions": float([r for r in rows if r["feature"] == f and r["quantity"] == q and r["position"] == pos][0]["value"])
    comp = [{c: max(val(f, c), 0.0) for c in COMP} for f in F]
    phi = np.array([val(f, "phi") for f in F]); tau = np.array([val(f, "tau") for f in F])
    m = np.array([[val(f, "position_mean_fitted", str(p)) for p in range(1, NPOS + 1)] for f in F])
    C = list(csv.DictReader(open(OUT / "followup_W0_correlations.csv")))
    mat = lambda name: np.array([[float(r["value"]) for r in C if r["matrix"] == name and int(r["row"]) == i and int(r["col"]) >= 0] for i in range(16)])
    return dict(features=F, comp=comp, phi=phi, tau=tau, m=m, R_person=mat("R_person"), R_within=mat("R_within"))
def layout():
    """Union layout (i_rate table of P, sorted by side and position) and, per feature, the mask of union rows where the feature has a value."""
    import followup_g as g, followup_w0 as w0
    M = g.load_master()
    T = {f: w0.feature_table(M, f) for f in g.FEATURES}
    U = T["i_rate"]
    L = dict(person=U["person"], partner=U["partner"], conv=U["conv"], call=U["call"], pos=U["pos"])
    mi = U["mi"]
    o = np.lexsort((L["pos"], L["call"]))
    Lc = w1.compact({k: v[o] for k, v in L.items()})
    mi = mi[o]
    present = np.array([np.isin(mi, T[f]["mi"]) for f in g.FEATURES])     # 16 x n
    real = np.full((16, mi.size), np.nan)
    for j, f in enumerate(g.FEATURES):
        pos = np.searchsorted(mi, T[f]["mi"]) if np.all(np.diff(mi) > 0) else None
        idx = {int(x): i for i, x in enumerate(mi)}
        real[j, [idx[int(x)] for x in T[f]["mi"]]] = T[f]["y"]
    return Lc, present, real
def pair_corr(V, present):
    nf = V.shape[0]; C = np.eye(nf)
    for a in range(nf):
        for b in range(a + 1, nf):
            k = present[a] & present[b]
            C[a, b] = C[b, a] = float(np.corrcoef(V[a, k], V[b, k])[0, 1])
    return C
# ------------------------------------------------------------------------------------------------ joint generator
def generate(rng, L, comp, phi, tau, d, m, Rp, Rw, a_pos=None):
    """Values (nf x n). Draw order as followup_w1.generate (person, partner, conversation, person-call, noisiness z, innovations), each as an (k, nf)
    standard normal block, then correlated by the Cholesky factor of the matching matrix."""
    nf, n, P = len(comp), L["person"].size, L["n_people"]
    cp, cw = np.linalg.cholesky(Rp), np.linalg.cholesky(Rw)
    zp = rng.standard_normal((P, nf)) @ cp.T
    zq = rng.standard_normal((int(L["partner"].max()) + 1, nf)) @ cw.T
    zc = rng.standard_normal((int(L["conv"].max()) + 1, nf)) @ cw.T
    zk = rng.standard_normal((int(L["call"].max()) + 1, nf)) @ cw.T
    zs_ = rng.standard_normal((P, nf))
    u = rng.standard_normal((n, nf)) @ cw.T
    V = np.empty((nf, n))
    same = np.r_[False, L["call"][1:] == L["call"][:-1]]
    first = L["pos"] == 1
    for j in range(nf):
        c = comp[j]
        if a_pos is not None:
            a = np.asarray(a_pos[j])[L["pos"] - 1]
        else:
            a = np.ones(n); a[first] = 1.0 - d
        s = np.sqrt(c["var_residual"] * np.exp(-2 * tau[j] ** 2)) * np.exp(tau[j] * zs_[:, j])[L["person"]]
        e = s * u[:, j]
        ph = phi[j]; cc = np.sqrt(1 - ph ** 2)
        for i in np.where(same)[0]:
            e[i] = ph * e[i - 1] + cc * s[i] * u[i, j]
        V[j] = (a * np.sqrt(c["var_person"]) * zp[L["person"], j] + np.sqrt(c["var_partner"]) * zq[L["partner"], j]
                + np.sqrt(c["var_conversation"]) * zc[L["conv"], j] + np.sqrt(c["var_person_call"]) * zk[L["call"], j] + e + np.asarray(m[j])[L["pos"] - 1])
    return V
# ------------------------------------------------------------------------------------------------ estimator for all features
class Joint:
    def __init__(self, L, V, present):
        self.L, self.present = L, present
        Wd = w1.as_windows(L)
        self.E = []
        for j in range(V.shape[0]):
            k = present[j]
            Wf = {kk: (vv[k] if isinstance(vv, np.ndarray) and vv.ndim == 1 and vv.size == k.size else vv) for kk, vv in Wd.items()}
            y = np.full(k.size, np.nan); y[k] = w1.zs(V[j, k])
            E = w1.Est(Wf, y[k])
            E.rows_union = np.where(k)[0][np.isfinite(e2.patterns(Wf, y[k])[0])]   # union row of every estimator row
            self.E.append(E)
        self.point = np.array([E.beta for E in self.E])
        self.bound_point = sum(E.bound_point for E in self.E)
    def shuffled(self, rng):
        keys = rng.random(self.L["person"].size)
        out, nb = np.empty((len(self.E), NPOS)), 0
        for j, E in enumerate(self.E):
            kf = keys[E.rows_union]
            order = np.argsort(E.W["call"], kind="stable")
            perm = np.lexsort((kf[order], E.W["call"][order]))
            ys = np.empty_like(E.y); ys[order] = E.y[order][perm]
            for b, (D, r, t) in enumerate(zip(E.designs, E.rows, E.th)):
                f = D.fit(ys[r], start=t); out[j, b] = E._b(f); nb += bool(f.get("at_bound"))
        return out, nb
    def redrawn(self, rng, scheme):
        P = self.L["n_people"]
        pick = rng.integers(0, P, P); copy = e2.copy_number(pick, P)
        out, nb, nf = np.full((len(self.E), NPOS), np.nan), 0, 0
        for j, E in enumerate(self.E):
            for b, (r, o, st, ln, t) in enumerate(zip(E.rows, E.prow, E.pst, E.pln, E.th)):
                lens = ln[pick]; tot = lens.sum()
                if tot < 10:
                    continue
                idx = r[o][np.repeat(st[pick], lens) + (np.arange(tot) - np.repeat(np.cumsum(lens) - lens, lens))]
                cp = np.repeat(copy, lens)
                try:
                    f = E.cr.Crossed(E.X(idx), [np.repeat(np.arange(P), lens), E.W["partner"][idx] + cp * E.qmax,
                                                E.W["conv"][idx] + (cp * E.cmax if scheme == "M1" else 0)]).fit(E.y[idx], start=t)
                except (TypeError, np.linalg.LinAlgError):
                    nf += 1; continue
                out[j, b] = E._b(f); nb += bool(f.get("at_bound"))
        return out, nb, nf
def m2_params(L, V, present, point, inp):
    comp, m, a = [], [], []
    for j in range(V.shape[0]):
        k = present[j]
        Lf = {kk: (vv[k] if isinstance(vv, np.ndarray) and vv.ndim == 1 and vv.size == k.size else vv) for kk, vv in L.items()}
        s = w1.m2_setup(Lf, w1.zs(V[j, k]), point[j])
        comp.append(s["comp"]); m.append(s["m"]); a.append(s["a"])
    return comp, m, a
# ------------------------------------------------------------------------------------------------ chunks
_G: dict = {}
def _init(L, present, inp):
    os.environ.setdefault("OMP_NUM_THREADS", "1"); _G.update(L=L, present=present, inp=inp)
def data_for(s, k):
    I, L = _G["inp"], _G["L"]
    V = generate(rng_for(s, k, 0), L, I["comp"], I["phi"], I["tau"], SETTINGS[s], I["m"], I["R_person"], I["R_within"])
    V[~_G["present"]] = np.nan
    return V
def chunk_path(work, s, k, kind, b0):
    return Path(work) / f"c_s{s}_{k:03d}_k{kind}_{b0:03d}.npz"
def task(t):
    s, k, kind, b0, n, work = t
    p = chunk_path(work, s, k, kind, b0)
    if p.exists():
        return str(p)
    t0 = time.time(); I = _G["inp"]
    V = data_for(s, k)
    J = Joint(_G["L"], V, _G["present"])
    res = dict(seconds=0.0)
    if kind == 0:
        res.update(point=J.point, bound=J.bound_point, corr=pair_corr(V, _G["present"]))
    elif kind == 1:
        sh = [J.shuffled(rng_for(s, k, 1 + r)) for r in range(b0, b0 + n)]
        res.update(beta=np.array([x[0] for x in sh]), bound=sum(x[1] for x in sh), failed=0)
    elif kind == 2:
        rd = [J.redrawn(rng_for(s, k, 501 + r), "M1") for r in range(b0, b0 + n)]
        res.update(beta=np.array([x[0] for x in rd]), bound=sum(x[1] for x in rd), failed=sum(x[2] for x in rd))
    else:
        comp, m, a = m2_params(_G["L"], V, _G["present"], J.point, I)
        out, nb = [], 0
        for r in range(b0, b0 + n):
            V2 = generate(rng_for(s, k, 801 + r), _G["L"], comp, I["phi"], I["tau"], 0.0, m, I["R_person"], I["R_within"], a_pos=a)
            V2[~_G["present"]] = np.nan
            J2 = Joint(_G["L"], V2, _G["present"]); out.append(J2.point); nb += J2.bound_point
        res.update(beta=np.array(out), bound=nb, failed=0)
    res["seconds"] = time.time() - t0
    tmp = p.with_suffix(".tmp.npz"); np.savez(tmp, **{kk: np.asarray(v) for kk, v in res.items()}); os.replace(tmp, p)
    return str(p)
def _init_truth(L10, present10, inp):
    os.environ.setdefault("OMP_NUM_THREADS", "1"); _G.update(L10=L10, present10=present10, inp=inp)
def truth_task(t):
    s, j, work = t
    p = Path(work) / f"truth_s{s}_{j:03d}.npz"
    if p.exists():
        return str(p)
    t0, I = time.time(), _G["inp"]
    V = generate(rng_for(s, 1000 + j, 0), _G["L10"], I["comp"], I["phi"], I["tau"], SETTINGS[s], I["m"], I["R_person"], I["R_within"])
    V[~_G["present10"]] = np.nan
    J = Joint(_G["L10"], V, _G["present10"])
    tmp = p.with_suffix(".tmp.npz"); np.savez(tmp, point=J.point, bound=J.bound_point, seconds=time.time() - t0); os.replace(tmp, p)
    return str(p)
if __name__ == "__main__":
    import followup_w2_rules as _rules   # command line, validations, summaries and rules live in followup_w2_rules.py
    _rules.main()
