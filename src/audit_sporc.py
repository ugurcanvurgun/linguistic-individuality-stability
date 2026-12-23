"""P1 corpus audit for SPoRC, from metadata tables only (no transcripts, no turn text).

Host unit: (podcast_id, normalized host name) where the episode lists exactly one
host name, so metrics.host_word_count belongs to that one host. Counts only are
written; no names, titles or corpus IDs leave this script.
"""
import argparse
import csv
import datetime as dt
from pathlib import Path

import polars as pl
import yaml

TRAILER_RE = r"(?i)\b(trailer|teaser|promo|coming soon)\b"
AD_RE = r"(?i)(advertisement|\bsponsored\b|\bads?\s*:)"


def load_cfg(root: Path) -> dict:
    return yaml.safe_load((root / "configs/study.yaml").read_text())


def week_index(ms_col: pl.Expr, start: dt.date) -> pl.Expr:
    d = pl.from_epoch(ms_col.cast(pl.Int64, strict=False), time_unit="ms").dt.date()
    return ((d - pl.lit(start)).dt.total_days() // 7).alias("week")


def episode_flow(ec, em, he, cfg):
    """Return (list of (step, count) over episodes, eligible host-episode frame)."""
    p = cfg["p1"]
    start = dt.date.fromisoformat(p["window_start"])
    end = dt.date.fromisoformat(p["window_end"])
    steps = [("episodes_in_corpus", ec.height)]
    df = ec.join(em.select("episode_id", "host_word_count"), on="episode_id", how="inner")
    steps.append(("with_diarized_turns", df.height))
    df = df.with_columns(
        pl.from_epoch(pl.col("episode_date").cast(pl.Int64, strict=False), time_unit="ms").dt.date().alias("d")
    )
    df = df.filter(pl.col("d").is_between(start, end))
    steps.append(("known_pub_date_in_window", df.height))
    df = df.filter(pl.col("language").str.to_lowercase().str.starts_with("en"))
    steps.append(("english_declared", df.height))
    # duplicates: same audio URL, or same title within a show; keep earliest, tie by id
    df = df.with_columns(pl.col("ep_title").fill_null("").str.to_lowercase().str.strip_chars().alias("_t"))
    df = df.sort(["d", "episode_id"])
    df = df.unique(subset=["mp3_url"], keep="first", maintain_order=True)
    df = df.unique(subset=["podcast_id", "_t"], keep="first", maintain_order=True)
    steps.append(("not_duplicate", df.height))
    df = df.filter(
        (pl.col("duration_seconds") >= p["min_duration_seconds"])
        & ~pl.col("_t").str.contains(TRAILER_RE)
        & ~pl.col("_t").str.contains(AD_RE)
    )
    steps.append(("not_trailer_or_ad", df.height))
    scripted = set(p["scripted_categories"])
    cat_cols = [f"category{i}" for i in range(1, 11)]
    is_scripted = pl.any_horizontal(*[pl.col(c).fill_null("").str.to_lowercase().is_in(scripted) for c in cat_cols])
    df = df.filter(~is_scripted)
    steps.append(("not_scripted_category", df.height))
    nh = he.group_by("episode_id").agg(pl.col("name_normalized").n_unique().alias("n_hosts"))
    df = df.join(nh, on="episode_id", how="left").with_columns(pl.col("n_hosts").fill_null(0))
    steps.append(("with_host_name", df.filter(pl.col("n_hosts") >= 1).height))
    steps.append(("exactly_one_host_name", df.filter(pl.col("n_hosts") == 1).height))
    single = df.filter(pl.col("n_hosts") == 1).join(
        he.select("episode_id", "name_normalized"), on="episode_id", how="inner"
    )
    single = single.filter(pl.col("host_word_count") >= p["min_host_words"])
    steps.append(("host_words_at_least_min", single.height))
    single = single.with_columns(((pl.col("d") - pl.lit(start)).dt.total_days() // 7).alias("week"))
    return steps, single


def host_counts(he_eps, thresholds=(1, 3, 5, 7)):
    """he_eps: eligible host-episodes with podcast_id, name_normalized, week."""
    hosts = he_eps.group_by(["podcast_id", "name_normalized"]).agg(
        pl.col("week").n_unique().alias("weeks"), pl.col("episode_id").n_unique().alias("eps")
    )
    out = [(f"hosts_with_{k}plus_weeks", hosts.filter(pl.col("weeks") >= k).height) for k in thresholds]
    return hosts, out


def run(root: Path):
    cfg = load_cfg(root)
    meta = root / cfg["sporc"]["local_dir"] / "metadata"
    ec = pl.read_parquet(meta / "episode_catalog.parquet")
    em = pl.read_parquet(meta / "episode_metrics.parquet")
    he = pl.read_parquet(meta / "host_episode_index.parquet")
    steps, single = episode_flow(ec, em, he, cfg)
    rows = [("episode", s, n) for s, n in steps]
    hosts, hc = host_counts(single)
    rows += [("host_unit", s, n) for s, n in hc]
    k = cfg["p1"]["min_weeks_pass"]
    ok = hosts.filter(pl.col("weeks") >= k)
    rows.append(("show", f"shows_with_a_host_with_{k}plus_weeks", ok["podcast_id"].n_unique()))
    # strict sensitivity: drop host names that occur as eligible host on more than one show
    multi = single.group_by("name_normalized").agg(pl.col("podcast_id").n_unique().alias("s")).filter(pl.col("s") > 1)
    rows.append(("sensitivity", f"hosts_{k}plus_weeks_name_on_one_show_only",
                 ok.filter(~pl.col("name_normalized").is_in(multi["name_normalized"].implode())).height))
    # show-team sensitivity: all single-host-episode host words pooled per show
    team = single.group_by("podcast_id").agg(pl.col("week").n_unique().alias("weeks"))
    rows.append(("sensitivity", f"shows_with_{k}plus_weeks_any_single_host_episode", team.filter(pl.col("weeks") >= k).height))
    outdir = root / "pilot"
    with open(outdir / "cohort_flow.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["level", "step", "count"])
        w.writerows(rows)
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(Path(__file__).resolve().parents[1]))
    for r in run(Path(ap.parse_args().root)):
        print(*r, sep=",")
