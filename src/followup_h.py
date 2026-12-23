"""Follow-up H (research plan 12g; sensitivity, NOT a replacement for the main analysis; follow-up, planned after the main results; the main results
are unchanged). The first call turn is kept. First turns can contain audio from before the partner arrived, so the numbers show what the first turn
does to the start of the call; they are not a corrected main result.
The stretch table with the first turn kept is built by `src/build_windows.py --cohort main --include-first-turn` (file
data/derived/main_candor_windows_first_turn_included.parquet, column first_turn_words). This file reruns the G design on it (src/followup_g.py, same
code, joint re-draw and joint shuffle, 1,000 and 1,000, seeds SeedSequence([20270101, 72, v, kind, r]); v = 0 first turn kept with bins 0 to 10, v = 1
bin 0 split at minute 1.5 into 12 bins) and writes the H tables next to the main numbers (G version 0, which has to be computed first with the same counts).
Modes   hash --write | --check   sha256 of the main derived files before and after the build (they must not change)
        counts                   plan 12g (a) to (d): stretches in bins 0 to 2 in both tables and the share that comes from the first turn
        run                      version 0 and version 1 (bin 0 split) and the tables
Usage   STUDY1_MAIN_RUN=1 OMP_NUM_THREADS=1 .venv/bin/python src/followup_h.py run
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import os
import sys
import time
from pathlib import Path
import numpy as np
import polars as pl
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import followup_g as g  # noqa: E402
import par  # noqa: E402
CODE_H = 72                                   # ASCII "H"
FT_TABLE = ROOT / "data/derived/main_candor_windows_first_turn_included.parquet"
WORK = ROOT / "data/derived/followup_h"
MAIN_FILES = ["data/derived/main_candor_windows.parquet", "data/derived/main_sporc_windows.parquet", "data/derived/layout_candor_main.parquet",
              "data/derived/main_build_info.json"]
THREE = ("pronoun_rate", "assent_rate", "filler_rate")
HALF = 1.5
def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for blk in iter(lambda: fh.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()
def hashes(root=ROOT, files=MAIN_FILES):
    return {f: sha(root / f) for f in files if (root / f).exists()}
def first_turn_counts(main, ft, bins=(0, 1, 2)):
    """Plan 12g (a) to (d). main, ft = size-250 stretch tables (polars; ft has first_turn_words). One row per 3-minute bin."""
    rows = []
    for b in bins:
        sel = lambda d: d.filter((pl.col("minute") >= 3.0 * b) & (pl.col("minute") < 3.0 * (b + 1)))
        m, f = sel(main), sel(ft)
        any_ft = int((f["first_turn_words"] > 0).sum())
        big = int((f["first_turn_words"] >= 125).sum())
        pm, pf = set(m["person"].to_list()), set(f["person"].to_list())
        rows.append(dict(bin=b, stretches_main=m.height, stretches_first_turn_table=f.height, stretches_added=f.height - m.height,
                         stretches_with_first_turn_words=any_ft, share_with_first_turn_words=any_ft / f.height if f.height else np.nan,
                         stretches_with_125_first_turn_words=big, share_with_125_first_turn_words=big / f.height if f.height else np.nan,
                         people_main=len(pm), people_first_turn_table=len(pf), people_in_both=len(pm & pf)))
    return rows
def half_bin_people(ft):
    a = ft.filter(pl.col("minute") < HALF)
    b = ft.filter((pl.col("minute") >= HALF) & (pl.col("minute") < 3.0))
    return dict(people_bin0a=int(a["person"].n_unique()), stretches_bin0a=a.height, people_bin0b=int(b["person"].n_unique()), stretches_bin0b=b.height,
                min_people_required=g.MIN_PEOPLE)
def side_by_side(rows_ft, rows_main):
    """Add the main-run values (G version 0) and the difference to each first-turn row of the same row type and name."""
    idx = {(r["row_type"], r["name"]): r for r in rows_main}
    out = []
    for r in rows_ft:
        m = idx.get((r["row_type"], r["name"]))
        r = dict(r)
        for k in ("beta_first", "later_level", "ratio", "ratio_lo", "ratio_hi", "contrast_C", "C_lo", "C_hi", "rise", "rise_lo", "rise_hi"):
            r[k + "_main"] = m[k] if m else np.nan
            r[k + "_diff"] = r[k] - m[k] if m else np.nan
        out.append(r)
    return out
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["hash", "counts", "run"])
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--shuffles", type=int, default=1000)
    ap.add_argument("--redraws", type=int, default=1000)
    ap.add_argument("--features", nargs="*", default=g.FEATURES)
    ap.add_argument("--table", default=str(FT_TABLE))
    ap.add_argument("--main-table", default=str(g.MAIN_TABLE))
    ap.add_argument("--main-work", default=str(g.WORK))
    ap.add_argument("--work", default=str(WORK))
    ap.add_argument("--out", default=str(g.OUT))
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--chunk", type=int, default=g.CHUNK)
    a = ap.parse_args(argv)
    out, work = Path(a.out), Path(a.work)
    out.mkdir(parents=True, exist_ok=True)
    log = lambda s: print(time.strftime("%H:%M:%S"), s, flush=True)
    if a.mode == "hash":
        p = ROOT / "data/derived/followup_h/main_hashes.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        if a.write:
            p.write_text(json.dumps(hashes(), indent=1))
            log(f"hashes written: {p}")
        else:
            before, now = json.loads(p.read_text()), hashes()
            same = before == now
            log(f"main derived files byte-identical: {same}")
            sys.exit(0 if same else 2)
        return
    if os.environ.get("STUDY1_MAIN_RUN") != "1":
        sys.exit("set STUDY1_MAIN_RUN=1 (the main-cohort tables are read)")
    main_t = g.load_master(a.main_table)
    ft_t = g.load_master(a.table)
    counts = first_turn_counts(main_t, ft_t)
    halves = half_bin_people(ft_t)
    g.write_csv(out / "followup_H_first_turn_counts.csv", counts)
    g.write_csv(out / "followup_H_half_bin_counts.csv", [halves])
    log(f"counts written; half bins: {halves}")
    if a.mode == "counts":
        return
    nw, mn = par.workers()
    if a.workers:
        nw = min(nw, a.workers)
    t0 = time.time()
    s_main = g.make_spec(0, a.features, a.main_table)
    s0 = g.make_spec(0, a.features, a.table, name="H", seed_code=CODE_H, people="all")
    specs = [s0]
    estimable = halves["people_bin0a"] >= g.MIN_PEOPLE and halves["people_bin0b"] >= g.MIN_PEOPLE
    s1 = g.make_spec(1, a.features, a.table, name="H", seed_code=CODE_H, people="all", split=True, max_bin=11)
    if estimable:
        specs.append(s1)
    else:
        log("bin 0 halves: fewer than the required people in a half; version h1 is reported as counts only")
    g.compute([(s, a.shuffles, a.redraws) for s in specs], work, nw, mn, log, a.chunk)
    _, _, _, _, rows_main, series_main, _ = g.summaries_for(s_main, a.shuffles, a.redraws, Path(a.main_work))
    R0, p0, sh0, bt0, rows0, ser0, cnt0 = g.summaries_for(s0, a.shuffles, a.redraws, work)
    ratio = [dict(table_version=0, **{k: v for k, v in r.items() if k != "version"}) for r in rows_main]
    ratio += [dict(table_version=1, **{k: v for k, v in r.items() if k != "version"}) for r in side_by_side(rows0, rows_main)]
    main_idx = {(r["row_type"], r["name"], r["curve"], r["bin"]): r for r in series_main}
    series = [dict(table_version=0, **{k: v for k, v in r.items() if k != "version"}) for r in series_main]
    for r in ser0:
        m = main_idx.get((r["row_type"], r["name"], r["curve"], r["bin"]))
        series.append(dict(table_version=1, **{k: v for k, v in r.items() if k != "version"}, main_coefficient=m["coefficient"] if m else np.nan,
                           main_lo=m["lo"] if m else np.nan, main_hi=m["hi"] if m else np.nan))
    cnts = [dict(table_version=1, **{k: v for k, v in r.items() if k != "version"}) for r in cnt0]
    if estimable:
        ms = [0.0, HALF] + [3.0 * b for b in range(1, 11)]
        R1, p1, sh1, bt1, rows1, ser1, cnt1 = g.summaries_for(s1, a.shuffles, a.redraws, work, firsts={0.0: 0, HALF: 1}, later_from=2, minute_starts=ms)
        ratio += [dict(table_version=2, **{k: v for k, v in r.items() if k != "version"}) for r in rows1]
        series += [dict(table_version=2, **{k: v for k, v in r.items() if k != "version"}) for r in ser1]
        cnts += [dict(table_version=2, **{k: v for k, v in r.items() if k != "version"}) for r in cnt1]
    per = []
    for f in THREE:
        if f not in a.features:
            continue
        m = next(r for r in rows_main if r["row_type"] == "feature" and r["name"] == f)
        h = next(r for r in rows0 if r["row_type"] == "feature" and r["name"] == f)
        per.append(dict(feature=f, rise_main=m["rise"], rise_main_lo=m["rise_lo"], rise_main_hi=m["rise_hi"], rise_main_p=m["rise_p_shuffle"],
                        rise_main_p_corrected=m["rise_p_corrected"], rise_first_turn=h["rise"], rise_first_turn_lo=h["rise_lo"], rise_first_turn_hi=h["rise_hi"],
                        rise_first_turn_p=h["rise_p_shuffle"], rise_first_turn_p_corrected=h["rise_p_corrected"], difference=h["rise"] - m["rise"]))
    g.write_csv(out / "followup_H_ratio_contrast.csv", ratio)
    g.write_csv(out / "followup_H_series.csv", series)
    g.write_csv(out / "followup_H_counts.csv", cnts)
    g.write_csv(out / "followup_H_per_feature_rise.csv", per)
    g.add_manifest(out, dict(step="12g H first turn kept", shuffles=a.shuffles, redraws=a.redraws, workers=nw, seed=f"SeedSequence([{g.SEED0}, {CODE_H}, v, kind, r])",
                             runtime_seconds=round(time.time() - t0), versions=g.versions_info(), code_hashes=g.code_hashes(("followup_h.py", "build_windows.py", "make_layouts.py")), label="added after the main results"))
    log("tables written")
if __name__ == "__main__":
    main()
