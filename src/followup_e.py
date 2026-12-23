"""Follow-up E (research plan section 12e E; added after the main results): how different are people. Descriptive.
Data: 500-word stretches of the main windows files; people (CANDOR) or hosts (SPoRC, solo and guest episodes pooled) with 4+ such stretches and a value for every
feature (the follow-up C cohort). A call (CANDOR) or episode (SPoRC) level = mean of the call's 500-word stretch values; own pattern = mean over the person's stretches.
Fixed before the run (never tuned; the plan leaves the representative features open, chosen here before the run: the six of the preview figure):
  distribution   10th, 50th, 90th percentile of people's own patterns in everyday units (rates x100 for the proportion features; filler rate per 1,000 words;
                 assent per 100 words; speaking rate in words per minute). Family = mean of its features' z-scores (z from the cohort's person-level mean and SD),
                 percentiles in SD units of the single features.
  consistency    people with 2+ calls: one random call against the mean of the person's other calls, Pearson r across people; 200 random draws of the call
                 (seed SeedSequence([20261251, corpus, unit])), mean and 95% range of r.
  ratio (a)      people with 2+ calls: SD (ddof 1) of people's call-averaged levels / root-mean-square over people of the SD (ddof 1) of their call levels.
                 "Everyone alike" reference: call levels shuffled across people (each person keeps the number of calls), 200 shuffles
                 (seed SeedSequence([20261250, corpus, unit])), mean and 95% range of the ratio.
  by gap (b)     consecutive calls of a person (ordered by day offset, then call key); pairs with a gap of up to 14 days, and of 60 days or more; Pearson r across
                 pairs and the numbers of pairs and people.
  person share   Experiment 1 Table 2 (CANDOR: strangers; SPoRC: mean of host alone and host with a guest); family = mean over its features.
unit = feature index (0-15) or 100 + family index. Results go to the appendix by default.
Histograms (followup_E_histograms.csv): 30 equal bins between the 1st and 99th percentile (values outside are counted in the end bins), counts only.
Usage: python src/followup_e.py [--out DIR] [--draws N]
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
import followup_c as fc  # noqa: E402
SEED_RATIO, SEED_CONS = 20261250, 20261251
LABEL = "added after the main results"
MIN_STRETCHES, WORDS = 4, 500
GAP_SHORT, GAP_LONG = 14, 60
FAMILIES = ["disfluency", "speech_rate", "interaction", "function_words", "part_of_speech", "lexical_sophistication"]
REPRESENTATIVE = {"speech_rate": "speech_rate", "disfluency": "filler_rate", "interaction": "assent_rate", "function_words": "i_rate",
                  "part_of_speech": "noun_rate", "lexical_sophistication": "log_word_freq"}
# everyday unit: (multiplier on the stored value, label)
UNITS = {"speech_rate": (1, "words per minute"), "filler_rate": (1, "um and uh per 1,000 words"), "um_ratio": (100, "um as % of um and uh"),
         "assent_rate": (1, "yeah, okay per 100 words"), "log_word_freq": (1, "average log word frequency")}
for _f in S.TEXT_FEATURES[:-1]:
    UNITS[_f] = (100, "per 100 words")
def unit_of(f):
    return UNITS[f]
def call_levels(path, key, call, feats):
    """Cohort (people with 4+ stretches and complete person means) and their call levels. Returns person ids, call ids, days, levels (calls x features, NaN allowed),
    person-level means (people x features), counts."""
    import polars as pl
    d = pl.read_parquet(path).filter(pl.col("size") == WORDS)
    pm = d.group_by(key).agg([pl.col(f).mean() for f in feats] + [pl.len().alias("stretches")])
    n_all = pm.height
    pm = pm.filter(pl.col("stretches") >= MIN_STRETCHES)
    n4 = pm.height
    pm = pm.drop_nulls().drop_nans().sort(key)
    people = pm[key].to_list()
    d = d.filter(pl.col(key).is_in(people))
    cl = d.group_by([key, call]).agg([pl.col(f).mean() for f in feats] + [pl.col("day").first(), pl.len().alias("n")]).sort([key, "day", call])
    pidx = {p: i for i, p in enumerate(people)}
    pid = np.array([pidx[p] for p in cl[key].to_list()])
    L = cl.select(feats).to_numpy().astype(float)
    L[np.isnan(L)] = np.nan
    return dict(pid=pid, day=cl["day"].to_numpy().astype(float), L=L, PM=pm.select(feats).to_numpy().astype(float),
                counts=dict(people_in_windows=n_all, people_with_4plus_stretches=n4, people_used=len(people), calls_used=cl.height, stretches_used=int(d.height)))
def _groups(pid, y):
    """Keep calls with a value and people with 2+ of them; return arrays sorted by person plus segment starts."""
    ok = ~np.isnan(y)
    pid, y = pid[ok], y[ok]
    u, inv, cnt = np.unique(pid, return_inverse=True, return_counts=True)
    keep = cnt[inv] >= 2
    pid, y = pid[keep], y[keep]
    u, inv, cnt = np.unique(pid, return_inverse=True, return_counts=True)
    return inv, y, cnt
def ratio_stat(inv, y, cnt):
    """Between-person SD of call-averaged levels / root-mean-square within-person SD (people with 2+ calls)."""
    starts = np.r_[0, np.cumsum(cnt)[:-1]]
    order = np.argsort(inv, kind="stable")
    y = y[order]
    s = np.add.reduceat(y, starts)
    m = s / cnt
    ss = np.add.reduceat((y - np.repeat(m, cnt)) ** 2, starts)
    within = np.sqrt(np.mean(ss / (cnt - 1)))
    return float(np.std(m, ddof=1) / within)
def ratio_with_reference(pid, y, draws, rng):
    inv, yy, cnt = _groups(pid, y)
    if cnt.size < 3:
        return None
    r = ratio_stat(inv, yy, cnt)
    ref = np.array([ratio_stat(inv, rng.permutation(yy), cnt) for _ in range(draws)])
    return dict(people=int(cnt.size), calls=int(cnt.sum()), ratio=r, ref_mean=float(ref.mean()), ref_lo=float(np.percentile(ref, 2.5)), ref_hi=float(np.percentile(ref, 97.5)))
def consistency(pid, y, draws, rng):
    """One random call against the mean of the person's other calls; r across people; repeated over random draws of the call."""
    inv, yy, cnt = _groups(pid, y)
    if cnt.size < 3:
        return None
    order = np.argsort(inv, kind="stable")
    yy = yy[order]
    starts = np.r_[0, np.cumsum(cnt)[:-1]]
    tot = np.add.reduceat(yy, starts)
    rs = []
    for _ in range(draws):
        pick = starts + (rng.random(cnt.size) * cnt).astype(int)
        one = yy[pick]
        rs.append(np.corrcoef(one, (tot - one) / (cnt - 1))[0, 1])
    rs = np.array(rs)
    return dict(people=int(cnt.size), r_mean=float(rs.mean()), r_lo=float(np.percentile(rs, 2.5)), r_hi=float(np.percentile(rs, 97.5)))
def by_gap(pid, day, y):
    """Consecutive calls of the same person (rows already ordered by person, day, call key): r for gaps <= 14 days and >= 60 days."""
    out = {}
    ok = ~np.isnan(y)
    pid, day, y = pid[ok], day[ok], y[ok]
    same = pid[1:] == pid[:-1]
    gap = (day[1:] - day[:-1])[same]
    a, b, who = y[:-1][same], y[1:][same], pid[1:][same]
    for name, sel in (("up_to_14_days", gap <= GAP_SHORT), ("60_days_or_more", gap >= GAP_LONG)):
        n = int(sel.sum())
        out[name] = dict(pairs=n, people=int(np.unique(who[sel]).size), r=float(np.corrcoef(a[sel], b[sel])[0, 1]) if n >= 3 else None,
                         median_gap_days=float(np.median(gap[sel])) if n else None)
    return out
def pctl(v):
    return [float(x) for x in np.percentile(v, [10, 50, 90])]
def analyse(corpus, ci, D, feats, shares, draws):
    pid, day, L, PM = D["pid"], D["day"], D["L"], D["PM"]
    mu, sd = PM.mean(0), PM.std(0, ddof=1)
    Z, ZP = (L - mu) / sd, (PM - mu) / sd
    rows = []
    units = [(f, i, S.FAMILY[f], "feature", L[:, i], PM[:, i], shares[f]) for i, f in enumerate(feats)]
    fams = [f for f in FAMILIES if any(S.FAMILY[x] == f for x in feats)]
    for k, fam in enumerate(fams):
        idx = [i for i, f in enumerate(feats) if S.FAMILY[f] == fam]
        units.append((fam, 100 + k, fam, "family", Z[:, idx].mean(1), ZP[:, idx].mean(1), float(np.mean([shares[feats[i]] for i in idx]))))
    for name, u, fam, level, y, pm, share in units:
        mult = unit_of(name)[0] if level == "feature" else 1
        lab = unit_of(name)[1] if level == "feature" else "mean of the family's standardised features (SD of people)"
        p10, p50, p90 = pctl(pm * mult)
        rng_r = np.random.default_rng(np.random.SeedSequence([SEED_RATIO, ci, u]))
        rng_c = np.random.default_rng(np.random.SeedSequence([SEED_CONS, ci, u]))
        rt, cs, gp = ratio_with_reference(pid, y, draws, rng_r), consistency(pid, y, draws, rng_c), by_gap(pid, day, y)
        row = dict(corpus=corpus, level=level, name=name, family=fam, representative=bool(level == "feature" and REPRESENTATIVE.get(fam) == name), unit=lab,
                   people=int(pm.size), p10=round(p10, 4), p50=round(p50, 4), p90=round(p90, 4), sd_people=round(float(np.std(pm * mult, ddof=1)), 4),
                   people_2plus_calls=cs["people"], calls_2plus=rt["calls"],
                   consistency_r_mean=round(cs["r_mean"], 4), consistency_r_lo=round(cs["r_lo"], 4), consistency_r_hi=round(cs["r_hi"], 4),
                   between_within_ratio=round(rt["ratio"], 4), alike_ratio_mean=round(rt["ref_mean"], 4), alike_ratio_lo=round(rt["ref_lo"], 4), alike_ratio_hi=round(rt["ref_hi"], 4),
                   person_share_exp1=round(share, 4), shuffles=draws, random_call_draws=draws, label=LABEL)
        for g, v in gp.items():
            row[f"gap_{g}_pairs"], row[f"gap_{g}_people"] = v["pairs"], v["people"]
            row[f"gap_{g}_r"] = None if v["r"] is None else round(v["r"], 4)
            row[f"gap_{g}_median_gap_days"] = v["median_gap_days"]
        rows.append(row)
    return rows
def run(out, draws):
    out.mkdir(parents=True, exist_ok=True)
    jobs = [("candor", "data/derived/main_candor_windows.parquet", "person", "conv", S.CANDOR_FEATURES),
            ("sporc", "data/derived/main_sporc_windows.parquet", "host", "episode", S.SPORC_FEATURES)]
    rows, info, hists = [], {}, []
    for ci, (corpus, path, key, call, feats) in enumerate(jobs):
        D = call_levels(ROOT / path, key, call, feats)
        rows += analyse(corpus, ci, D, feats, fc.table2_shares(corpus, feats), draws)
        info[corpus] = D["counts"]
        for i, f in enumerate(feats):
            if f in REPRESENTATIVE.values():                       # histogram of people's own patterns (counts only), 30 equal bins from p1 to p99
                v = D["PM"][:, i] * unit_of(f)[0]
                edges = np.linspace(*np.percentile(v, [1, 99]), 31)
                cnt = np.histogram(np.clip(v, edges[0], edges[-1]), edges)[0]
                hists += [dict(corpus=corpus, feature=f, bin_lo=round(float(edges[b]), 4), bin_hi=round(float(edges[b + 1]), 4), people=int(cnt[b]), label=LABEL) for b in range(30)]
    fc.write_csv(out / "followup_E_people_differ.csv", rows)
    fc.write_csv(out / "followup_E_histograms.csv", hists)
    return rows, info
if __name__ == "__main__":
    arg = lambda k, d: type(d)(sys.argv[sys.argv.index(k) + 1]) if k in sys.argv else d
    out = Path(arg("--out", str(fa.OUT)))
    t0 = time.time()
    rows, info = run(out, arg("--draws", 200))
    entry = dict(step="12e E how different are people", corpora=info, shuffles=arg("--draws", 200), random_call_draws=arg("--draws", 200),
                 seeds=f"SeedSequence([{SEED_RATIO}, corpus, unit]) shuffles; SeedSequence([{SEED_CONS}, corpus, unit]) random call", runtime_seconds=round(time.time() - t0, 1),
                 versions=fa.versions(), code_hashes=fa.sha(__file__, HERE / "followup_c.py", HERE / "study_exps.py"), label=LABEL,
                 workers="1 (single process; seconds of compute)")
    fa.append_manifest(entry, out)
    print(json.dumps(entry))
