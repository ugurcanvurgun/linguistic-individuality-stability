"""Fetch SPoRC turn text for the shows of a cohort into data/audit_cache/<podcast_id>.parquet (gitignored);
the main cohort goes to data/turns_cache_main/ (--from-main-cohort) so the pilot cache and the no-names sample stay unchanged.

Tracked replacement for the ad-hoc fetch used in pilot 1. Reads the private key map to find which shows are
needed, so it only works where data/private/ exists. Downloads one row group per show from the pinned revision.
Usage: .venv/bin/python scripts/fetch_sporc_turns.py [--from-cohort | --from-main-cohort | --podcast-ids FILE] [--cache-dir DIR]
"""
import argparse, csv, os, sys
from pathlib import Path
import polars as pl, pyarrow.parquet as pq, pyarrow.compute as pc, yaml

ROOT = Path(__file__).resolve().parents[1]

def _shows_of(cohort_csv):
    """Corpus show ids of the show keys in a cohort file (pilot_cohort.csv or main_cohort_sporc.csv)."""
    keys = set(pl.read_csv(ROOT / cohort_csv)["show_key"].to_list())
    km = pl.read_csv(ROOT / "data/private/key_map.csv").filter(pl.col("kind") == "show")
    return sorted(set(km.filter(pl.col("study_key").is_in(sorted(keys)))["corpus_id"].to_list()))
def needed_from_cohort():
    return _shows_of("data/derived/pilot_cohort.csv")
def needed_from_main_cohort():
    return _shows_of("data/derived/main_cohort_sporc.csv")
def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--from-cohort", action="store_true", help="pilot shows (data/derived/pilot_cohort.csv)")
    g.add_argument("--from-main-cohort", action="store_true", help="main shows (data/derived/main_cohort_sporc.csv) into data/turns_cache_main/")
    g.add_argument("--podcast-ids", help="text file with one podcast_id per line (keep it in data/private/)")
    ap.add_argument("--cache-dir", help="output directory (default data/audit_cache, or data/turns_cache_main with --from-main-cohort)")
    a = ap.parse_args()
    rev = yaml.safe_load(open(ROOT / "configs/study.yaml"))["sporc"]["revision"]
    if a.from_cohort:
        pids = needed_from_cohort()
    elif a.from_main_cohort:
        pids = needed_from_main_cohort()
    else:
        pids = [l.strip() for l in open(a.podcast_ids) if l.strip()]
    from huggingface_hub import HfFileSystem
    fs = HfFileSystem()
    smap = pq.read_table(ROOT / "data/sporc/metadata/shard_map.parquet")
    out_dir = Path(a.cache_dir) if a.cache_dir else ROOT / ("data/turns_cache_main" if a.from_main_cohort else "data/audit_cache")
    out_dir.mkdir(parents=True, exist_ok=True)
    done = missing = 0
    for p in pids:
        out = out_dir / f"{p}.parquet"
        if out.exists():
            done += 1; continue
        loc = smap.filter(pc.and_(pc.equal(smap["podcast_id"], p), pc.equal(smap["tree"], "turns_text"))).to_pylist()
        if not loc:
            missing += 1; continue
        with fs.open(f"datasets/blitt/SPoRC@{rev}/turns/text/{loc[0]['part']}", "rb") as f:
            t = pq.ParquetFile(f).read_row_group(loc[0]["row_group"])
        pq.write_table(t, out); done += 1
    print(f"shows cached: {done}, without turn text: {missing}")

if __name__ == "__main__":
    sys.exit(main())
