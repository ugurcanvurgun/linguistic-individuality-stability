"""Follow-up C (research plan section 12e C; added after the main results): redundancy of the validated features. Description of the set only.
The decision rule below applies to FUTURE studies only; Study 1 keeps all 16 features.
Data: person-level own patterns = each person's (CANDOR) or host's (SPoRC) mean over all their 500-word stretches, per feature; people with 4+ such
stretches and a value for every feature. Corpora separately: CANDOR main cohort 16 features, SPoRC main hosts 12 features (solo and guest episodes pooled).
Pilot people and hosts are not in the main windows files. Fixed before the run (never tuned):
  (1) person-level correlation matrix (Pearson);
  (2) unique person share of a feature = 1 - R^2 from the regression of its person-level means on the other features' person-level means (OLS across people);
  (3) number of dimensions k = number of leading eigenvalues of the correlation matrix above the 95th percentile of eigenvalues of correlation matrices of
      independent normal data of the same size (Horn parallel analysis, 1,000 draws, seed SeedSequence([20261232, corpus])); loadings of a k-factor model
      (principal-axis factoring, communalities iterated to 1e-6 or 500 iterations, then varimax rotation), sign set so that the largest loading is positive.
  Decision rule for future studies (plan 12e C): flag a feature as redundant if its unique person share < 0.20 AND |r| > 0.80 with another feature; of a flagged
  pair the feature with the higher person share in Table 2 (CANDOR: strangers; SPoRC: mean of host alone and host with a guest) is kept.
  By construction (reported as such, not as a finding): all pronouns with I/we/you; filler rate with um ratio; part-of-speech rates with function words.
A dry run on the 50 pilot people (--pilot) checks the code only and drives no decision.
Usage: python src/followup_c.py [--pilot] [--out DIR] [--draws N]
"""
from __future__ import annotations
import csv
import json
import sys
import time
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import study_exps as S  # noqa: E402
import followup_a as fa  # noqa: E402
SEED_C = 20261232
LABEL = "added after the main results"
MIN_STRETCHES, WORDS = 4, 500
UNIQUE_CUT, R_CUT = 0.20, 0.80
BY_CONSTRUCTION = [("pronoun_rate", f) for f in ("i_rate", "we_rate", "you_rate")] + [("filler_rate", "um_ratio")] + \
    [(p, f) for p in ("noun_rate", "verb_rate", "adverb_rate") for f in S.TEXT_FEATURES[:8]]
def person_means(path, key, feats):
    """Person-level own patterns: mean over 500-word stretches; people with >= MIN_STRETCHES stretches and complete features."""
    import polars as pl
    d = pl.read_parquet(path).filter(pl.col("size") == WORDS)
    cnt = d.group_by(key).len().rename({"len": "stretches"})
    pm = d.group_by(key).agg([pl.col(f).mean() for f in feats]).join(cnt, on=key)
    n_all = pm.height
    pm = pm.filter(pl.col("stretches") >= MIN_STRETCHES)
    n4 = pm.height
    pm = pm.drop_nulls().drop_nans()
    return pm.select(feats).to_numpy().astype(float), dict(people_in_windows=n_all, people_with_4plus_stretches=n4, people_used=pm.height,
                                                          stretches_used=int(pm["stretches"].sum()))
def corr(X):
    return np.corrcoef(X, rowvar=False)
def unique_share(X):
    """1 - R^2 of each feature regressed (OLS, with intercept) on the others across people."""
    n, p = X.shape
    out = []
    for j in range(p):
        o = [k for k in range(p) if k != j]
        A = np.c_[np.ones(n), X[:, o]]
        b = np.linalg.lstsq(A, X[:, j], rcond=None)[0]
        r2 = 1 - ((X[:, j] - A @ b) ** 2).sum() / ((X[:, j] - X[:, j].mean()) ** 2).sum()
        out.append(1 - r2)
    return np.array(out)
def parallel_analysis(R, n, draws, seed):
    ev = np.sort(np.linalg.eigvalsh(R))[::-1]
    rng = np.random.default_rng(seed)
    p = R.shape[0]
    sim = np.array([np.sort(np.linalg.eigvalsh(np.corrcoef(rng.standard_normal((n, p)), rowvar=False)))[::-1] for _ in range(draws)])
    thr = np.percentile(sim, 95, axis=0)
    above = ev > thr
    k = int(np.argmin(above)) if not above.all() else p
    return ev, thr, k
def varimax(L, iters=500):
    p, k = L.shape
    if k < 2:
        return L
    Rm, d = np.eye(k), 0.0
    for _ in range(iters):
        Lr = L @ Rm
        u, s, vh = np.linalg.svd(L.T @ (Lr ** 3 - Lr @ np.diag((Lr ** 2).sum(0)) / p))
        Rm = u @ vh
        if s.sum() < d * (1 + 1e-9):
            break
        d = s.sum()
    return L @ Rm
def factor_loadings(R, k):
    """Principal-axis factoring with k factors, then varimax."""
    p = R.shape[0]
    h = 1 - 1 / np.diag(np.linalg.inv(R))          # start: squared multiple correlations
    for _ in range(500):
        Rr = R.copy()
        np.fill_diagonal(Rr, h)
        w, v = np.linalg.eigh(Rr)
        idx = np.argsort(w)[::-1][:k]
        L = v[:, idx] * np.sqrt(np.clip(w[idx], 0, None))
        h2 = (L ** 2).sum(1)
        if np.max(np.abs(h2 - h)) < 1e-6:
            h = h2
            break
        h = h2
    L = varimax(L)
    L = L * np.sign(L[np.abs(L).argmax(0), np.arange(L.shape[1])])
    order = np.argsort(-(L ** 2).sum(0))
    return L[:, order], h
def table2_shares(corpus, feats):
    rows = list(csv.DictReader(open(ROOT / "outputs/tables/table2_features.csv")))
    settings = ("strangers",) if corpus == "candor" else ("host_alone", "host_with_a_guest")
    return {f: float(np.mean([float(r["person_share"]) for r in rows if r["feature"] == f and r["setting"] in settings])) for f in feats}
def analyse(X, feats, corpus, draws, seed, shares):
    n, p = X.shape
    Z = (X - X.mean(0)) / X.std(0, ddof=1)
    R = corr(Z)
    u = unique_share(Z)
    ev, thr, k = parallel_analysis(R, n, draws, seed)
    L, h = factor_loadings(R, k) if k >= 1 else (np.zeros((p, 0)), np.zeros(p))
    rows_c = [dict(corpus=corpus, feature=feats[a], other_feature=feats[b], person_level_r=round(float(R[a, b]), 4), label=LABEL)
              for a in range(p) for b in range(p)]
    top = []
    rows_f = []
    for j, f in enumerate(feats):
        o = [(abs(R[j, g]), g) for g in range(p) if g != j]
        m, g = max(o)
        top.append((m, g))
        row = dict(corpus=corpus, feature=f, family=S.FAMILY[f], people=n, unique_person_share=round(float(u[j]), 4), r_squared_with_others=round(float(1 - u[j]), 4),
                   largest_abs_r=round(float(m), 4), partner_of_largest_r=feats[g], table2_person_share=round(shares[f], 4),
                   unique_below_0_20=bool(u[j] < UNIQUE_CUT), r_above_0_80=bool(m > R_CUT), flagged_future=bool(u[j] < UNIQUE_CUT and m > R_CUT),
                   communality=round(float(h[j]), 4) if k else None, label=LABEL)
        for q in range(k):
            row[f"loading_{q + 1}"] = round(float(L[j, q]), 4)
        rows_f.append(row)
    kept = {}
    for r in rows_f:
        if r["flagged_future"]:
            pair = r["partner_of_largest_r"]
            kept[r["feature"]] = r["feature"] if r["table2_person_share"] >= shares[pair] else pair
    for r in rows_f:
        r["kept_for_future_studies"] = (kept.get(r["feature"], r["feature"]) == r["feature"]) if r["flagged_future"] else True
    rows_pa = [dict(corpus=corpus, component=i + 1, eigenvalue=round(float(ev[i]), 4), random_95th_percentile=round(float(thr[i]), 4), above=bool(ev[i] > thr[i]),
                    cumulative_share=round(float(ev[:i + 1].sum() / p), 4), label=LABEL) for i in range(p)]
    cons = [dict(corpus=corpus, feature=a, other_feature=b, person_level_r=round(float(R[feats.index(a), feats.index(b)]), 4),
                 unique_share_of_first=round(float(u[feats.index(a)]), 4), reason="by construction", label=LABEL)
            for a, b in BY_CONSTRUCTION if a in feats and b in feats]
    return dict(n=n, k=k, rows_c=rows_c, rows_f=rows_f, rows_pa=rows_pa, cons=cons, R=R, u=u, L=L, ev=ev, thr=thr)
def write_csv(path, rows):
    cols = list(dict.fromkeys(c for r in rows for c in r))
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
def run(pilot, out, draws):
    out.mkdir(parents=True, exist_ok=True)
    pre = "pilot" if pilot else "main"
    jobs = [("candor", f"data/derived/{pre}_candor_windows.parquet", "person", S.CANDOR_FEATURES),
            ("sporc", f"data/derived/{pre}_sporc_windows.parquet", "host", S.SPORC_FEATURES)]
    res, info, allr = {}, {}, dict(c=[], f=[], pa=[], cons=[])
    for ci, (corpus, path, key, feats) in enumerate(jobs):
        X, cnt = person_means(ROOT / path, key, feats)
        a = analyse(X, feats, corpus, draws, np.random.SeedSequence([SEED_C, ci]), table2_shares(corpus, feats))
        res[corpus] = a
        info[corpus] = dict(cnt, dimensions_parallel_analysis=a["k"], features=len(feats), flagged_for_future=[r["feature"] for r in a["rows_f"] if r["flagged_future"]],
                            min_unique_share=round(float(a["u"].min()), 4), max_abs_r=round(float(np.max(np.abs(a["R"] - np.eye(len(feats))))), 4))
        for s, k in (("c", "rows_c"), ("f", "rows_f"), ("pa", "rows_pa"), ("cons", "cons")):
            allr[s] += a[k]
    if not pilot:
        write_csv(out / "followup_C_correlations.csv", allr["c"])
        write_csv(out / "followup_C_unique_share_and_loadings.csv", allr["f"])
        write_csv(out / "followup_C_parallel_analysis.csv", allr["pa"])
        write_csv(out / "followup_C_by_construction.csv", allr["cons"])
    return res, info
if __name__ == "__main__":
    arg = lambda k, d: type(d)(sys.argv[sys.argv.index(k) + 1]) if k in sys.argv else d
    out = Path(arg("--out", str(fa.OUT)))
    pilot = "--pilot" in sys.argv
    t0 = time.time()
    res, info = run(pilot, out, arg("--draws", 1000))
    entry = dict(step="12e C dry run on pilot people (code check only; nothing written)" if pilot else "12e C feature redundancy", corpora=info,
                 parallel_analysis_draws=arg("--draws", 1000), seed=f"SeedSequence([{SEED_C}, corpus])", runtime_seconds=round(time.time() - t0, 1),
                 versions=fa.versions(), code_hashes=fa.sha(__file__, HERE / "study_exps.py"), label=LABEL, workers="1 (single process; minutes of compute)")
    fa.append_manifest(entry, out)
    print(json.dumps(entry))
