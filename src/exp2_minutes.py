"""Experiment 2 (minutes within a conversation, CANDOR) and its simulation check R4 (re-pilot v2).
Method (research plan section 9, steps 1-5; regressions across people only, never a window or call matched to a person):
  1 own pattern  = mean of the feature over the person's windows in their OTHER calls (leave-one-call-out);
    partner pattern = mean over the partner's windows in the partner's other calls (partner must have another eligible call).
  2 per 3-minute bin: window value ~ own pattern (+ partner pattern) -> self-match (own) and convergence (partner) coefficients.
    Estimators: FAST = OLS with person-clustered standard errors (CR1) from per-person-and-bin sufficient statistics;
    FULL = crossed mixed model (1|person) + (1|partner) + (1|conversation), exact REML (src/crossed_reml.py, sparse Cholesky), per bin.
  3 shuffle null: window values shuffled within each person-call (tags and call means kept), same statistic recomputed.
  5 summary: plateau bin = first bin b such that all bins b..last stay inside the 95% interval of the LAST bin used (Wald, clustered);
    rise = mean coefficient over bins plateau..last minus the coefficient of bin 0; bootstrap = people resampled with replacement
    (whole person histories), 95% percentile interval; the plateau is re-determined in every replicate and shuffle.
FIXED RULES (R4; the analysis plan; written before any simulation was run; not changed after seeing results)
  Simulation on the CANDOR main-cohort LAYOUT (people, calls, partners, windows per call, minute tags; values invented).
  Planted: person trait var 1.0, call state 0.1, conversation 0.1, window noise 0.3; self-match weight a(bin) = min(1, 0.1 + 0.9*bin/4)
  (rise, plateau bin 4) or 1 in every bin (no rise). 200 datasets per setting, seeds SeedSequence([20261203, setting, replicate]) spawned into data, full and fast streams.
  Rise DETECTED = bootstrap 95% interval of the rise above 0 AND shuffle p = (1 + #{shuffled rise >= observed}) / (1 + 200) <= 0.05
  (200 shuffles, 200 bootstrap replicates). Plateau recovered = estimated plateau bin within one bin of the planted bin 4.
  Pass: rise setting detected >= 80% and plateau within one bin >= 80%; no-rise setting detected <= 10%; shuffle null calibrated:
  share of no-rise datasets where the observed rise exceeds the shuffle 95th percentile (p <= 0.05) is <= 10%.
  Estimator (author decision, 29 Nov 2026, before any R4 result was seen): R4 is judged by the FULL crossed mixed model, used also
  inside every shuffle and bootstrap replicate. The FAST estimator is run on the same 400 datasets with the same counts and reported
  as information only (author decision); it is not the main-run method. Runtimes per fit, per curve and per dataset are recorded.
  Range (author decision): the 0-33 min range of the main curve was fixed in research plan section 9 before any R4 run; applying
  it to R4 was decided by the author after repeat 0 failed the plateau part. R4 repeat 1 uses
  bins 0..10 (last bin 30-33 min). Repeat 0 used all 19 bins with >=50 people (0-57 min) and is kept as simulation_exp2_repeat0.csv.
  Plateau definition, pass rules and seeds unchanged.
  Bootstrap of the full model: people resampled with replacement, each copy a new person level; conversation codes kept; partner codes kept
  in repeats 0 and 1; from repeat 2 (author decision 29 Nov 2026) every extra copy of a person gets its own partner codes
  (partner sharing across different people kept). Repeat 2 is a confirmation run after this method change: same seeds, rules and range.
Usage   python src/exp2_minutes.py sim [--repeat N] [--out FILE]   (repeat 2: --out pilot_v2/simulation_exp2_repeat2.csv; repeat 1 stays simulation_exp2.csv)
"""
from __future__ import annotations
import csv
import multiprocessing as mp
import sys
import time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import par  # noqa: E402

SEED = 20261203
REPS = 200
N_SHUFFLE = 200
N_BOOT = 200
BIN_MIN = 3.0
MIN_PEOPLE_BIN = 50
MAX_BIN = 10          # main minutes curve runs 0-33 min (author decision): bins 0..10, last bin 30-33 min
PLANT_BIN = 4
A0 = 0.1
VP, VS, VC, VE = 1.0, 0.1, 0.1, 0.3
POWER_MIN, PLATEAU_MIN, FALSE_MAX = 0.80, 0.80, 0.10
ALPHA = 0.05


# ----------------------------------------------------------------------------------------------- layout and windows
def load_windows(path=None, min_people=MIN_PEOPLE_BIN, max_bin=MAX_BIN):
    """Window table from the CANDOR layout parquet: arrays person, call, conv, partner, partner_in, minute, bin; call-level arrays."""
    import polars as pl
    d = pl.read_parquet(path or ROOT / "data/derived/layout_candor_main.parquet")
    n_win = d["n_win"].to_numpy()
    call = np.repeat(np.arange(d.height), n_win)
    minute = np.concatenate([np.asarray(t, float) for t in d["tags"].to_list()])
    return make_windows(d["person"].to_numpy()[call], call, d["conv"].to_numpy()[call], d["partner"].to_numpy()[call],
                        d["partner_in_cohort"].to_numpy()[call], minute, min_people, max_bin)


def make_windows(person, call, conv, partner, partner_in, minute, min_people=MIN_PEOPLE_BIN, max_bin=None):
    """Assemble the window dict; bins are 3 minutes, kept from 0 while each bin has >= min_people distinct people, and at most
    up to bin max_bin (None = no cap)."""
    person, call, conv, partner = (np.asarray(a) for a in (person, call, conv, partner))
    bn = np.floor(np.asarray(minute, float) / BIN_MIN).astype(int)
    _, pc = np.unique(person, return_inverse=True)
    counts = {}
    for b in np.unique(bn):
        counts[int(b)] = np.unique(pc[bn == b]).size
    last = -1
    while counts.get(last + 1, 0) >= min_people:
        last += 1
    if max_bin is not None:
        last = min(last, max_bin)
    keep = (bn >= 0) & (bn <= last)
    w = dict(person=pc[keep], call=np.unique(call[keep], return_inverse=True)[1], conv=conv[keep], partner=partner[keep],
             partner_in=np.asarray(partner_in)[keep].astype(bool), minute=np.asarray(minute, float)[keep], bin=bn[keep])
    w["n_people"] = int(pc.max() + 1)
    w["person_orig"] = np.unique(person)
    w["n_bins"] = last + 1
    w["n_calls"] = int(w["call"].max() + 1) if w["call"].size else 0
    return w


def zscore(y):
    return (y - np.mean(y)) / np.std(y)


def patterns(W, y):
    """Leave-one-call-out own pattern for every window (nan when the person has no other call with windows): mean of y over the
    person's windows in all OTHER calls. Returns (own, call sums, call counts, person sums, person counts)."""
    nc, npn = W["n_calls"], W["n_people"]
    call, person = W["call"], W["person"]
    csum = np.bincount(call, y, nc)
    cn = np.bincount(call, minlength=nc).astype(float)
    cperson = np.zeros(nc, int)
    cperson[call] = person
    psum = np.bincount(cperson, csum, npn)
    pn = np.bincount(cperson, cn, npn)
    with np.errstate(invalid="ignore", divide="ignore"):
        own_c = np.where(pn[cperson] - cn > 0, (psum[cperson] - csum) / (pn[cperson] - cn), np.nan)
    return own_c[call], csum, cn, psum, pn


def partner_pattern(W, y):
    """Partner pattern per window: mean over the partner's windows in the partner's calls other than this conversation (cohort
    partners only; nan otherwise). W['person_orig'] maps compact person codes back to the integers used in the partner column."""
    person_orig = W["person_orig"]
    nc, npn = W["n_calls"], W["n_people"]
    call = W["call"]
    csum = np.bincount(call, y, nc)
    cn = np.bincount(call, minlength=nc).astype(float)
    cperson = np.zeros(nc, int)
    cperson[call] = W["person"]
    cconv = np.zeros(nc, int)
    cconv[call] = W["conv"]
    cpart = np.zeros(nc, int)
    cpart[call] = W["partner"]
    cpin = np.zeros(nc, bool)
    cpin[call] = W["partner_in"]
    psum = np.bincount(cperson, csum, npn)
    pn = np.bincount(cperson, cn, npn)
    orig_to_compact = {int(o): i for i, o in enumerate(person_orig)}
    qc = np.array([orig_to_compact.get(int(q), -1) if f else -1 for q, f in zip(cpart, cpin)])
    # the partner's own call in the same conversation (if it is in the table): subtract it
    key = cperson.astype(np.int64) * (cconv.max() + 1) + cconv
    order = np.argsort(key)
    skey = key[order]
    look = np.where(qc >= 0, qc.astype(np.int64) * (cconv.max() + 1) + cconv, -1)
    pos = np.searchsorted(skey, look)
    pos = np.clip(pos, 0, nc - 1)
    found = (qc >= 0) & (skey[pos] == look)
    same = np.where(found, order[pos], -1)
    s_same = np.where(same >= 0, csum[np.maximum(same, 0)], 0.0)
    n_same = np.where(same >= 0, cn[np.maximum(same, 0)], 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        num = psum[np.maximum(qc, 0)] - s_same
        den = pn[np.maximum(qc, 0)] - n_same
        pc_ = np.where((qc >= 0) & (den > 0), num / den, np.nan)
    return pc_[call]


# ----------------------------------------------------------------------------------------------- fast estimator
def person_bin_stats(W, cols):
    """Per person and bin cross-products of the columns [1, regressors..., y]. cols: list of arrays (regressors then y)."""
    P, B = W["n_people"], W["n_bins"]
    M = np.column_stack([np.ones(W["person"].size)] + list(cols))
    d = M.shape[1]
    idx = W["person"] * B + W["bin"]
    out = np.zeros((P * B, d, d))
    for i in range(d):
        for j in range(i, d):
            out[:, i, j] = np.bincount(idx, M[:, i] * M[:, j], P * B)
            out[:, j, i] = out[:, i, j]
    return out.reshape(P, B, d, d)


def curve(stats, m=None):
    """Coefficients and CR1 clustered SEs per bin from weighted person-bin stats (m = person weights, default 1)."""
    P, B, d, _ = stats.shape
    k = d - 1
    m = np.ones(P) if m is None else m
    T = (m @ stats.reshape(P, -1)).reshape(B, d, d)
    G, h = T[:, :k, :k], T[:, :k, k]
    Ginv = np.linalg.pinv(G)
    beta = np.einsum("bij,bj->bi", Ginv, h)
    s = stats[:, :, :k, k] - np.einsum("pbij,bj->pbi", stats[:, :, :k, :k], beta)
    meat = np.einsum("p,pbi,pbj->bij", m, s, s)
    n_eff = (m > 0).sum()
    V = np.einsum("bij,bjk,bkl->bil", Ginv, meat, Ginv) * n_eff / max(n_eff - 1, 1)
    se = np.sqrt(np.maximum(np.einsum("bii->bi", V), 0))
    return beta, se


def plateau_rise(beta, se):
    """Plateau bin and rise from a coefficient curve (own coefficient). Final-bin interval = beta_L +- 1.96 se_L."""
    B = beta.size
    lo, hi = beta[-1] - 1.96 * se[-1], beta[-1] + 1.96 * se[-1]
    inside = (beta >= lo) & (beta <= hi)
    plat = B - 1
    while plat > 0 and inside[plat - 1]:
        plat -= 1
    return plat, float(np.mean(beta[plat:]) - beta[0])


def shuffle_within_calls(W, y, rng):
    order = np.argsort(W["call"], kind="stable")
    perm = np.lexsort((rng.random(order.size), W["call"][order]))
    ys = np.empty_like(y)
    ys[order] = y[order][perm]
    return ys


def analyze(W, y, rng, n_shuffle=N_SHUFFLE, n_boot=N_BOOT, partner=False):
    """Fast estimator on windows with values y. Returns dict with the self-match curve, plateau, rise, bootstrap interval,
    shuffle p and the detection decision (and the convergence curve when partner=True)."""
    own = patterns(W, y)[0]
    ok = np.isfinite(own)
    cols = [own]
    if partner:
        z = partner_pattern(W, y)
        cols.append(z)
        ok = ok & np.isfinite(z)
    Wk = {k: (v[ok] if isinstance(v, np.ndarray) and v.ndim == 1 and v.size == ok.size else v) for k, v in W.items()}
    cols = [c[ok] for c in cols]
    yk = y[ok]
    st = person_bin_stats(Wk, cols + [yk])
    beta, se = curve(st)
    plat, rise = plateau_rise(beta[:, 1], se[:, 1])
    P = Wk["n_people"]
    rb = []
    for _ in range(n_boot):
        m = np.bincount(rng.integers(0, P, P), minlength=P).astype(float)
        bb, ss = curve(st, m)
        rb.append(plateau_rise(bb[:, 1], ss[:, 1])[1])
    rs = []
    for _ in range(n_shuffle):
        ysh = shuffle_within_calls(Wk, yk, rng)
        bs_, ss_ = curve(person_bin_stats(Wk, cols + [ysh]))
        rs.append(plateau_rise(bs_[:, 1], ss_[:, 1])[1])
    rs = np.asarray(rs)
    lo, hi = np.percentile(rb, [2.5, 97.5])
    p = (1 + int((rs >= rise).sum())) / (1 + n_shuffle)
    out = dict(beta=beta[:, 1], se=se[:, 1], plateau=plat, rise=rise, rise_lo=float(lo), rise_hi=float(hi), p_shuffle=p,
               detected=bool(lo > 0 and p <= ALPHA), shuffle_null_exceeded=bool(p <= ALPHA), shuffle_q95=float(np.percentile(rs, 95)))
    if partner:
        out.update(beta_partner=beta[:, 2], se_partner=se[:, 2])
    return out


# ----------------------------------------------------------------------------------------------- full crossed mixed model
def full_curve(W, y, partner=False):
    """Crossed mixed model per bin: y ~ own (+ partner pattern) + (1|person) + (1|partner) + (1|conversation), exact REML
    (sparse penalised least squares, src/crossed_reml.py; agrees with statsmodels MixedLM). Own-coefficient and SE per bin."""
    import crossed_reml as cr
    own = patterns(W, y)[0]
    ok = np.isfinite(own)
    z = None
    if partner:
        z = partner_pattern(W, y)
        ok = ok & np.isfinite(z)
    beta, se = [], []
    for b in range(W["n_bins"]):
        s = ok & (W["bin"] == b)
        X = np.column_stack([np.ones(s.sum()), own[s]] + ([z[s]] if partner else []))
        f = cr.Crossed(X, [W["person"][s], W["partner"][s], W["conv"][s]]).fit(y[s])
        beta.append(f["beta"][1])
        se.append(f["se"][1])
    return np.array(beta), np.array(se)


def copy_number(pick, P):
    """For a bootstrap draw `pick` (person index per slot): 0 for the first slot holding a person, 1 for the second, ... (order of the slots)."""
    order = np.argsort(pick, kind="stable")
    cnt = np.bincount(pick, minlength=P)
    start = np.cumsum(cnt) - cnt
    out = np.empty(pick.size, int)
    out[order] = np.arange(pick.size) - np.repeat(start, cnt)
    return out
def analyze_full(W, y, rng, n_shuffle=N_SHUFFLE, n_boot=N_BOOT, partner_factor=True, partner_term=False, partner_copies=True, cov=None):
    """FULL crossed mixed model everywhere (author decision): point curve, shuffles within calls (own pattern unchanged because
    call means are preserved; designs reused, warm starts) and person-clustered bootstrap replicates (people resampled with
    whole histories, each copy a new person; partner and conversation codes kept). Same detection rule as analyze().
    partner_factor=False drops the (1|partner) term (host-only analyses without a partner, Experiment 3).
    partner_term=True adds the partner pattern as a second fixed effect (own + partner pattern; windows need both): the own
    coefficient is the self-match curve of that model, the partner coefficient the convergence curve. The partner pattern is
    unchanged by within-call shuffles (call means kept) and is carried with its window in the bootstrap. The keys *_partner
    then give plateau, rise, bootstrap interval, shuffle p and detection for the convergence curve. rng use is identical with
    and without partner_term.
    partner_copies=True (author decision 29 Nov 2026; one bootstrap rule for Experiments 1 and 2): when a person is drawn
    more than once in a bootstrap replicate, every extra copy gets its own partner codes (copy c of a person meeting partner q gets a new code), so
    identical rows of two copies are not read as a shared partner effect; partner sharing across different people is kept. False = the rule of the
    re-pilot (partner codes kept for every copy), used only to reproduce the pilot end-to-end numbers.
    cov (follow-up 12d, topic control): optional (windows x q) array of extra fixed-effect covariates, one row per window of W, appended after the own and
    partner-pattern columns in every fit (point, shuffles, re-draws); the coefficients tracked are unchanged. Within-call shuffles move the values of y only
    (covariates stay with their window). None = the main-run model."""
    import crossed_reml as cr
    own = patterns(W, y)[0]
    ok = np.isfinite(own)
    zp = None
    if partner_term:
        zp = partner_pattern(W, y)
        ok = ok & np.isfinite(zp)
    Wk = {k: (v[ok] if isinstance(v, np.ndarray) and v.ndim == 1 and v.size == ok.size else v) for k, v in W.items()}
    ok_y, ok_own = y[ok], own[ok]
    ok_z = zp[ok] if partner_term else None
    ok_cov = None if cov is None else np.asarray(cov, float)[ok]
    nco = 2 if partner_term else 1                       # coefficients tracked: own (column 1), partner pattern (column 2)
    B = Wk["n_bins"]
    rows = [np.where(Wk["bin"] == b)[0] for b in range(B)]
    def facs(r, person=None, partner=None):
        return ([Wk["person"][r] if person is None else person] + ([Wk["partner"][r] if partner is None else partner] if partner_factor else [])
                + [Wk["conv"][r]])
    def xmat(r):
        return np.column_stack([np.ones(r.size), ok_own[r]] + ([ok_z[r]] if partner_term else []) + ([] if ok_cov is None else [ok_cov[r]]))
    designs = [cr.Crossed(xmat(r), facs(r)) for r in rows]
    t0 = time.time()
    fits = [d.fit(ok_y[r]) for d, r in zip(designs, rows)]
    t_point = time.time() - t0
    BETA = np.array([[f["beta"][1 + j] for f in fits] for j in range(nco)])
    SE = np.array([[f["se"][1 + j] for f in fits] for j in range(nco)])
    th = [f["theta"] for f in fits]
    pr = [plateau_rise(BETA[j], SE[j]) for j in range(nco)]
    ts = time.time()
    rs, shuf_beta = [], []
    for _ in range(n_shuffle):
        ysh = shuffle_within_calls(Wk, ok_y, rng)
        bb, ss = [[] for _ in range(nco)], [[] for _ in range(nco)]
        for d, r, t in zip(designs, rows, th):
            f = d.fit(ysh[r], start=t)
            for j in range(nco):
                bb[j].append(f["beta"][1 + j])
                ss[j].append(f["se"][1 + j])
        rs.append([plateau_rise(np.array(bb[j]), np.array(ss[j]))[1] for j in range(nco)])
        shuf_beta.append([bb[j] for j in range(nco)])
    t_shuffle = (time.time() - ts) / max(n_shuffle, 1)
    rs = np.asarray(rs).reshape(n_shuffle, nco)
    P = Wk["n_people"]
    prow = [np.argsort(Wk["person"][r], kind="stable") for r in rows]
    pst = [np.searchsorted(Wk["person"][r][o], np.arange(P)) for r, o in zip(rows, prow)]
    pln = [np.bincount(Wk["person"][r], minlength=P) for r in rows]
    tb = time.time()
    rb = []
    qmax = int(Wk["partner"].max()) + 1 if partner_factor and Wk["partner"].size else 0
    boot_failed = 0
    for _ in range(n_boot):
        pick = rng.integers(0, P, P)
        copy = copy_number(pick, P) if partner_copies else np.zeros(P, int)
        bb, ss = [[] for _ in range(nco)], [[] for _ in range(nco)]
        for b, (r, o, st, ln, t) in enumerate(zip(rows, prow, pst, pln, th)):
            lens = ln[pick]
            tot = lens.sum()
            if tot < 10:
                for j in range(nco):
                    bb[j].append(np.nan); ss[j].append(np.nan)
                continue
            idx = r[o][np.repeat(st[pick], lens) + (np.arange(tot) - np.repeat(np.cumsum(lens) - lens, lens))]
            newp = np.repeat(np.arange(P), lens)
            newq = Wk["partner"][idx] + np.repeat(copy, lens) * qmax if partner_factor else None
            try:
                f = cr.Crossed(xmat(idx), facs(idx, newp, newq)).fit(ok_y[idx], start=t)
            except (TypeError, np.linalg.LinAlgError):      # singular resampled design (tiny groups): the replicate counts as failed, like tot < 10
                boot_failed += 1
                for j in range(nco):
                    bb[j].append(np.nan); ss[j].append(np.nan)
                continue
            for j in range(nco):
                bb[j].append(f["beta"][1 + j])
                ss[j].append(f["se"][1 + j])
        rb.append([plateau_rise(np.array(bb[j]), np.array(ss[j]))[1] if np.isfinite(bb[j]).all() else np.nan for j in range(nco)])
    t_boot = (time.time() - tb) / max(n_boot, 1)
    rb = np.asarray(rb).reshape(n_boot, nco)
    def summ(j):
        lo, hi = np.nanpercentile(rb[:, j], [2.5, 97.5])
        p = (1 + int((rs[:, j] >= pr[j][1]).sum())) / (1 + n_shuffle)
        return lo, hi, p
    lo, hi, p = summ(0)
    out = dict(beta=BETA[0], se=SE[0], plateau=pr[0][0], rise=pr[0][1], rise_lo=float(lo), rise_hi=float(hi), p_shuffle=p,
               detected=bool(lo > 0 and p <= ALPHA), shuffle_null_exceeded=bool(p <= ALPHA), t_point_curve=t_point,
               beta_shuffle=np.mean(np.asarray(shuf_beta), axis=0)[0] if shuf_beta else np.full(B, np.nan), t_shuffle_curve=t_shuffle, t_boot_curve=t_boot, boot_failed_fits=boot_failed, t_bin_median=t_point / max(B, 1))
    if partner_term:
        lo2, hi2, p2 = summ(1)
        out.update(beta_partner=BETA[1], se_partner=SE[1], plateau_partner=pr[1][0], rise_partner=pr[1][1], rise_partner_lo=float(lo2),
                   rise_partner_hi=float(hi2), p_shuffle_partner=p2, detected_partner=bool(lo2 > 0 and p2 <= ALPHA))
    return out
# ----------------------------------------------------------------------------------------------- simulation
def simulate_values(rng, W, rise, plant_bin=PLANT_BIN, a0=A0):
    P, nc = W["n_people"], W["n_calls"]
    a = np.minimum(1.0, a0 + (1 - a0) * np.arange(W["n_bins"]) / plant_bin) if rise else np.ones(W["n_bins"])
    theta = rng.normal(0, np.sqrt(VP), P)
    state = rng.normal(0, np.sqrt(VS), nc)
    _, cinv = np.unique(W["conv"], return_inverse=True)
    conv = rng.normal(0, np.sqrt(VC), cinv.max() + 1)
    return a[W["bin"]] * theta[W["person"]] + state[W["call"]] + conv[cinv] + rng.normal(0, np.sqrt(VE), W["person"].size)


_G = {}


def _init(W):
    import os
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    _G["W"] = W


def run_one(task):
    """One simulated dataset: FULL crossed model with shuffles and bootstrap (judges R4) and the FAST estimator on the same
    data and the same resampling counts (information only). Each estimator gets its own seeded stream."""
    si, rep, n_shuffle, n_boot = task
    W = _G["W"]
    ss = np.random.SeedSequence([SEED, si, rep]).spawn(3)
    y = simulate_values(np.random.default_rng(ss[0]), W, rise=(si == 0))
    t0 = time.time()
    rf = analyze_full(W, y, np.random.default_rng(ss[1]), n_shuffle, n_boot)
    t_full = time.time() - t0
    t0 = time.time()
    ra = analyze(W, y, np.random.default_rng(ss[2]), n_shuffle, n_boot)
    t_fast = time.time() - t0
    return dict(si=si, rep=rep, full=rf, fast=ra, t_full=t_full, t_fast=t_fast,
                z_full=wald_rise_z(rf["beta"], rf["se"], rf["plateau"]), z_fast=wald_rise_z(ra["beta"], ra["se"], ra["plateau"]))


def wald_rise_z(beta, se, plat):
    m = beta.size - plat
    var_level = np.sum(se[plat:] ** 2) / m ** 2
    return float((np.mean(beta[plat:]) - beta[0]) / np.sqrt(var_level + se[0] ** 2))


SETTINGS = ["rise_planted", "no_rise"]


def run_sim(reps=REPS, n_shuffle=N_SHUFFLE, n_boot=N_BOOT, repeat=0, out=None):
    W = load_windows()
    nw, mn = par.workers()
    rows = []

    def add(setting, metric, value, threshold="", result="", note=""):
        rows.append(dict(setting=setting, metric=metric, value=value if isinstance(value, str) else round(float(value), 4),
                         threshold=threshold, result=result, reps=reps, notes=note))
    res = {}
    for si, name in enumerate(SETTINGS):
        t0 = time.time()
        with mp.Pool(nw, initializer=_init, initargs=(W,)) as pool:
            res[si] = list(pool.imap(run_one, par.guarded(((si, r, n_shuffle, n_boot) for r in range(reps)), mn), chunksize=1))
        print(name, f"{time.time() - t0:.0f}s", flush=True)
    add("layout", "people", W["n_people"])
    add("layout", "person_calls", W["n_calls"])
    add("layout", "windows", W["person"].size)
    add("layout", "bins_used_3min", W["n_bins"])
    verdict = {}
    for est in ("full", "fast"):
        r0 = [r[est] for r in res[0]]
        r1 = [r[est] for r in res[1]]
        det0 = float(np.mean([r["detected"] for r in r0]))
        plat = float(np.mean([abs(r["plateau"] - PLANT_BIN) <= 1 for r in r0]))
        det1 = float(np.mean([r["detected"] for r in r1]))
        nul = float(np.mean([r["shuffle_null_exceeded"] for r in r1]))
        verdict[est] = det0 >= POWER_MIN and plat >= PLATEAU_MIN and det1 <= FALSE_MAX and nul <= FALSE_MAX
        judged = est == "full"
        lab = "" if judged else "fast_"
        res_ = (lambda ok: "PASS" if ok else "FAIL") if judged else (lambda ok: "info")
        note = "full crossed mixed model (judges R4)" if judged else "fast OLS estimator, information only; not the main-run method"
        add("rise_planted", lab + "rise_detected_share", det0, f">={POWER_MIN}", res_(det0 >= POWER_MIN), note)
        add("rise_planted", lab + "plateau_within_one_bin_share", plat, f">={PLATEAU_MIN}", res_(plat >= PLATEAU_MIN),
            f"planted plateau bin {PLANT_BIN}; " + note)
        add("rise_planted", lab + "plateau_bin_mean", np.mean([r["plateau"] for r in r0]), "information only", "info")
        add("rise_planted", lab + "plateau_bin_sd", np.std([r["plateau"] for r in r0]), "information only", "info")
        add("rise_planted", lab + "rise_mean_coefficient_units", np.mean([r["rise"] for r in r0]), "information only", "info",
            "planted rise 0.9")
        add("no_rise", lab + "rise_detected_share", det1, f"<={FALSE_MAX}", res_(det1 <= FALSE_MAX), note)
        add("no_rise", lab + "shuffle_null_false_detection_share", nul, f"<={FALSE_MAX}", res_(nul <= FALSE_MAX),
            "observed rise above the shuffle 95th percentile (p<=0.05); " + note)
        add("no_rise", lab + "bootstrap_interval_above_zero_share", np.mean([r["rise_lo"] > 0 for r in r1]), "information only", "info")
        add("no_rise", lab + "rise_mean_coefficient_units", np.mean([r["rise"] for r in r1]), "information only", "info")
    allr = res[0] + res[1]
    for si, name in enumerate(SETTINGS):
        sub = res[si]
        add(name, "fast_vs_full_mean_abs_coefficient_difference",
            np.mean([np.mean(np.abs(r["fast"]["beta"] - r["full"]["beta"])) for r in sub]), "information only", "info")
        add(name, "fast_vs_full_same_plateau_bin_share", np.mean([r["fast"]["plateau"] == r["full"]["plateau"] for r in sub]),
            "information only", "info")
        add(name, "fast_vs_full_same_detection_share", np.mean([r["fast"]["detected"] == r["full"]["detected"] for r in sub]),
            "information only", "info")
        add(name, "fast_mean_se_final_bin", np.mean([r["fast"]["se"][-1] for r in sub]), "information only", "info")
        add(name, "full_mean_se_final_bin", np.mean([r["full"]["se"][-1] for r in sub]), "information only", "info")
    add("both", "full_seconds_per_bin_fit_median", np.median([r["full"]["t_bin_median"] for r in allr]), "information only", "info",
        "one REML fit of one 3-minute bin, cold start, one worker")
    add("both", "full_seconds_per_curve_point_fit_median", np.median([r["full"]["t_point_curve"] for r in allr]), "information only",
        "info", "all bins, cold start")
    add("both", "full_seconds_per_curve_shuffle_median", np.median([r["full"]["t_shuffle_curve"] for r in allr]), "information only",
        "info", "all bins, warm start")
    add("both", "full_seconds_per_curve_bootstrap_median", np.median([r["full"]["t_boot_curve"] for r in allr]), "information only",
        "info", "all bins, warm start, new design per replicate")
    add("both", "full_seconds_per_dataset_median", np.median([r["t_full"] for r in allr]), "information only", "info",
        f"curve + {n_shuffle} shuffles + {n_boot} bootstrap replicates, one feature, one worker")
    add("both", "fast_seconds_per_dataset_median", np.median([r["t_fast"] for r in allr]), "information only", "info",
        f"curve + {n_shuffle} shuffles + {n_boot} bootstrap replicates, one feature, one worker")
    add("both", "workers", nw, "information only", "info")
    add("all", "R4_overall", "", "all four rules, full model", "PASS" if verdict["full"] else "FAIL",
        f"repeat_number={repeat}; fast estimator would give {'PASS' if verdict['fast'] else 'FAIL'} (information only)")
    cols = ["setting", "metric", "value", "threshold", "result", "reps", "notes"]
    with open(out or ROOT / "pilot_v2/simulation_exp2.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, cols)
        w.writeheader()
        w.writerows(rows)
    return rows


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "sim":
        rep = int(sys.argv[sys.argv.index("--repeat") + 1]) if "--repeat" in sys.argv else 0
        out = sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv else None
        t0 = time.time()
        run_sim(repeat=rep, out=out)
        print("elapsed_s", round(time.time() - t0, 1))
    else:
        sys.exit("usage: exp2_minutes.py sim [--repeat N]")
