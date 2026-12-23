import datetime as dt
import sys
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import audit_sporc as a  # noqa: E402

CFG = {"p1": {"window_start": "2020-05-01", "window_end": "2020-06-30", "min_host_words": 1000,
              "min_weeks_pass": 5, "min_duration_seconds": 300, "scripted_categories": ["fiction"]}}


def ms(day):
    return str(int(dt.datetime(2020, 5, day, 12).timestamp() * 1000))


def frames(rows):
    base = {"podcast_id": "p", "ep_title": "t", "duration_seconds": 1800.0, "language": "en-US",
            "category1": "business", **{f"category{i}": "" for i in range(2, 11)}}
    ec = pl.DataFrame([{**base, "mp3_url": f"u{i}", "ep_title": f"t{i}", "episode_id": f"e{i}",
                        "episode_date": ms(r.pop("day", 2)), **r} for i, r in enumerate(rows)])
    em = pl.DataFrame({"episode_id": ec["episode_id"], "host_word_count": [1500] * ec.height})
    he = pl.DataFrame({"episode_id": ec["episode_id"], "name_normalized": ["h"] * ec.height,
                       "name_original": ["H"] * ec.height, "podcast_id": ec["podcast_id"]})
    return ec, em, he


def test_weeks_and_exclusions():
    rows = [{"day": 2}, {"day": 9}, {"day": 16}, {"day": 16, "ep_title": "Big Trailer"},
            {"day": 23, "language": "fr"}, {"day": 24, "category1": "fiction"}, {"day": 30, "duration_seconds": 60.0}]
    ec, em, he = frames(rows)
    ec = ec.with_columns(pl.when(pl.col("episode_id") == "e3").then(pl.lit("big trailer")).otherwise(pl.col("ep_title")).alias("ep_title"))
    steps, single = a.episode_flow(ec, em, he, CFG)
    assert sorted(single["week"].to_list()) == [0, 1, 2]
    hosts, out = a.host_counts(single)
    assert hosts["weeks"].to_list() == [3]
    assert dict(out)["hosts_with_3plus_weeks"] == 1 and dict(out)["hosts_with_5plus_weeks"] == 0


def test_duplicate_url_and_multi_host_dropped():
    ec, em, he = frames([{"day": 2}, {"day": 9}])
    ec = ec.with_columns(pl.lit("same").alias("mp3_url"))
    _, single = a.episode_flow(ec, em, he, CFG)
    assert single.height == 1
    ec, em, he = frames([{"day": 2}])
    he = pl.concat([he, he.with_columns(pl.lit("h2").alias("name_normalized"))])
    _, single = a.episode_flow(ec, em, he, CFG)
    assert single.height == 0
