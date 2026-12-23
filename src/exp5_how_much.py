"""Experiment 5 (FEAT-003): how much is needed? Reliability of a person's own pattern for k = 1..5 conversations of M minutes (decision study).
Inputs  Exp 1 table (exp1_trait_state.csv, CANDOR, 500-word windows: variance components var_person, var_conversation, var_window, and var_partner when the partner part was fitted) and the CANDOR
        250-word window table (for the measured own words per minute and the resampling check).
Formula (research plan section 12; plan.md reading 6)   reliability(k, W) = vp / (vp + vs / k + ve / (k * W / 500))
        vp person, vs conversation, ve 500-word-window variance; W = own words per conversation = M minutes x measured median own words per minute
        (a conversation of W words holds W / 500 windows of 500 words).
Words per minute  median over person-calls with 3 or more windows of 250 * (windows - 1) / (minute of the last window - minute of the first window)
        (own words per elapsed minute, from window time tags only).
Resampling check (seeded; exp5_resamples draws per feature)  per draw, every person with at least k + 1 eligible calls contributes x = mean of the
        person's windows inside the first M minutes of k randomly chosen calls and y = mean of the person's windows in all other calls; the correlation of
        x and y across people is the empirical value; the predicted correlation is vp / sqrt(Vx Vy) with Vx = vp + vs/k + ve/(k W/500) and Vy the same
        with the mean number and mean length of the held-out calls. The people column is the mean number of people per draw; cells with fewer than 20 people are not reported. The check never matches a window or
        call to a person beyond the person's own key.
Output  exp5_how_much.csv (numbers and fixed labels only): feature rows and the median over the 16 features.
Grid    minutes 3, 6, ..., 33 (the Exp 2 range), k = 1..5. Fixed before any main value is read; not tuned.
"""
from __future__ import annotations
import csv
import sys
import zlib
from pathlib import Path
import numpy as np
import polars as pl
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
MINUTES = list(range(3, 34, 3))
KS = [1, 2, 3, 4, 5]
RESAMPLES = 200
MIN_PEOPLE_CELL = 20
WINDOW_WORDS = 500
def reliability(vp, vs, ve, k, words, vq=0.0):
    """Closed-form reliability of a person's pattern from k conversations of `words` own words each (500-word windows). vq = partner variance
    (CANDOR Exp 1 with the partner part): the k conversations are with k different partners, so it enters like the conversation variance."""
    return vp / (vp + (vs + vq) / k + ve / (k * words / WINDOW_WORDS))
def words_per_minute(d, size=250):
    """Median own words per elapsed minute over person-calls with 3 or more windows (window time tags only)."""
    w = d.filter(pl.col("size") == size).group_by("person", "conv").agg(pl.len().alias("n"), pl.col("minute").min().alias("t0"), pl.col("minute").max().alias("t1"))
    w = w.filter((pl.col("n") >= 3) & (pl.col("t1") > pl.col("t0")))
    return float(np.median(size * (w["n"].to_numpy() - 1) / (w["t1"].to_numpy() - w["t0"].to_numpy())))
def empirical_cell(own_call, S_all, N_all, S_m, N_m, k, rng, comp, words, draws):
    """Mean over `draws` resamples of the across-people correlation between the k-call early-minute mean and the mean of the other calls, and the
    mean predicted correlation. own_call = person code per call (calls sorted by person). Returns (people, empirical, predicted) or None."""
    P = int(own_call.max() + 1)
    ncalls = np.bincount(own_call, minlength=P)
    elig = ncalls >= k + 1
    if elig.sum() < MIN_PEOPLE_CELL:
        return None
    vp, vs, ve = comp[:3]
    vq = comp[3] if len(comp) > 3 else 0.0
    rs, ps, used = [], [], []
    start = np.cumsum(ncalls) - ncalls
    for _ in range(draws):
        key = rng.random(own_call.size)
        order = np.lexsort((key, own_call))
        rank = np.empty(own_call.size, int)
        rank[order] = np.arange(own_call.size) - np.repeat(start, ncalls)
        pick = (rank < k)
        xs = np.bincount(own_call, np.where(pick, S_m, 0.0), P)
        xn = np.bincount(own_call, np.where(pick, N_m, 0.0), P)
        ys = np.bincount(own_call, np.where(pick, 0.0, S_all), P)
        yn = np.bincount(own_call, np.where(pick, 0.0, N_all), P)
        ok = elig & (xn > 0) & (yn > 0)
        if ok.sum() < MIN_PEOPLE_CELL:
            continue
        x, y = xs[ok] / xn[ok], ys[ok] / yn[ok]
        if np.std(x) == 0 or np.std(y) == 0:
            continue
        rs.append(float(np.corrcoef(x, y)[0, 1]))
        m = float(np.mean(ncalls[ok] - k))
        wy = float(np.mean(yn[ok] / np.maximum(ncalls[ok] - k, 1))) * 250.0       # windows of 250 words per held-out call -> words
        vx = vp + (vs + vq) / k + ve / (k * words / WINDOW_WORDS)
        vy = vp + (vs + vq) / max(m, 1) + ve / (max(m, 1) * max(wy, 1) / WINDOW_WORDS)
        ps.append(vp / np.sqrt(vx * vy))
        used.append(int(ok.sum()))
    if not rs:
        return None
    return int(round(np.mean(used))), float(np.mean(rs)), float(np.mean(ps))
def run(candor, exp1_rows, seed, out, features=None, minutes=MINUTES, ks=KS, draws=RESAMPLES):
    """Exp 5 table for the CANDOR features present in the Exp 1 rows. Returns the rows (also written to out/exp5_how_much.csv)."""
    from study_exps import CANDOR_FEATURES, write_rows
    comp = {r["feature"]: (float(r["var_person"]), float(r["var_conversation"]), float(r["var_window"]), float(r.get("var_partner") or 0.0)) for r in exp1_rows
            if r["corpus"] == "candor" and r["subset"] == "all" and int(float(r["window_words"])) == WINDOW_WORDS}
    wpm = words_per_minute(candor)
    d = candor.filter(pl.col("size") == 250).sort("person", "conv", "k")
    rows = []
    for f in [f for f in CANDOR_FEATURES if f in comp and (features is None or f in features)]:
        dv = d.filter(pl.col(f).is_not_null() & pl.col(f).is_not_nan())
        g_all = dv.group_by("person", "conv", maintain_order=True).agg(pl.col(f).sum().alias("s"), pl.len().alias("n")).sort("person", "conv")
        person = np.unique(g_all["person"].to_numpy(), return_inverse=True)[1]
        rng = np.random.default_rng(np.random.SeedSequence([seed, 5, zlib.crc32(f.encode())]))
        for M in minutes:
            dm = dv.filter(pl.col("minute") < M).group_by("person", "conv").agg(pl.col(f).sum().alias("sm"), pl.len().alias("nm"))
            g = g_all.join(dm, on=["person", "conv"], how="left").fill_null(0).sort("person", "conv")
            S_all, N_all = g["s"].to_numpy().astype(float), g["n"].to_numpy().astype(float)
            S_m, N_m = g["sm"].to_numpy().astype(float), g["nm"].to_numpy().astype(float)
            words = M * wpm
            for k in ks:
                vp, vs, ve, vq = comp[f]
                row = dict(row_type="feature", feature=f, conversations=k, minutes=M, words=words, reliability=reliability(vp, vs, ve, k, words, vq),
                           people=float("nan"), resampled_correlation=float("nan"), predicted_correlation=float("nan"))
                e = empirical_cell(person, S_all, N_all, S_m, N_m, k, rng, comp[f], words, draws)
                if e:
                    row.update(people=e[0], resampled_correlation=e[1], predicted_correlation=e[2])
                rows.append(row)
    med = []
    for M in minutes:
        for k in ks:
            v = [r["reliability"] for r in rows if r["minutes"] == M and r["conversations"] == k]
            if v:
                med.append(dict(row_type="median_over_features", feature="", conversations=k, minutes=M, words=M * wpm, reliability=float(np.median(v)),
                                people=float("nan"), resampled_correlation=float("nan"), predicted_correlation=float("nan")))
    rows += med
    for r in rows:
        r["median_own_words_per_minute"] = wpm
    write_rows(Path(out) / "exp5_how_much.csv", rows)
    return rows
