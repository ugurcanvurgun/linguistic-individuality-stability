"""Cohort building for Study 1 (SPoRC): linkage rule, pilot cohort, identity-audit draw.

LINKAGE RULE (deterministic, metadata only, no voice matching, no text):
  A "host" is the pair (podcast_id, name_normalized) taken from the corpus's own
  host-episode index (host_episode_index.parquet, built by SPoRC from the catalog's
  host_predicted_names). Hosts are never linked across shows: the same name on two
  shows is two hosts, and a pilot host whose name also qualifies on another show is
  not drawn. Host words for an episode are metrics.host_word_count, used only on
  episodes that list exactly one host name (metadata cannot split words between
  several hosts). A cross-episode link is two eligible episodes of one host.
  Link confidence tier, from metadata only (thresholds in configs/study.yaml):
    coverage = share of the show's in-window diarized episodes listing this host name
    share    = median host_word_proportion over the host's eligible episodes
    high:   coverage >= coverage_high and share >= host_word_share_high
    low:    coverage <  coverage_low  or  share <  host_word_share_low
    medium: otherwise
De-identification at ingest: study keys are random (secrets), the key map is written to
data/private (chmod 600, gitignored). Everything under pilot/ and outputs/ holds keys only.
"""
import argparse
import csv
import datetime as dt
import os
import random
import secrets
from pathlib import Path

import polars as pl

from audit_sporc import episode_flow, load_cfg


def eligible_hosts(root: Path, cfg: dict):
    meta = root / cfg["sporc"]["local_dir"] / "metadata"
    ec = pl.read_parquet(meta / "episode_catalog.parquet")
    em = pl.read_parquet(meta / "episode_metrics.parquet")
    he = pl.read_parquet(meta / "host_episode_index.parquet")
    _, single = episode_flow(ec, em, he, cfg)
    start = dt.date.fromisoformat(cfg["p1"]["window_start"])
    single = single.join(em.select("episode_id", "host_word_proportion"), on="episode_id", how="left", suffix="_m")
    # one episode per (host, week): earliest date, ties by smallest episode_id
    single = single.sort(["podcast_id", "name_normalized", "week", "d", "episode_id"]).unique(
        subset=["podcast_id", "name_normalized", "week"], keep="first", maintain_order=True
    )
    # coverage denominator: show's diarized episodes dated in window (no other exclusions)
    allep = ec.join(em.select("episode_id"), on="episode_id").with_columns(
        pl.from_epoch(pl.col("episode_date").cast(pl.Int64, strict=False), time_unit="ms").dt.date().alias("_d")
    ).filter(pl.col("_d").is_between(start, dt.date.fromisoformat(cfg["p1"]["window_end"])))
    tot = allep.group_by("podcast_id").agg(pl.len().alias("show_eps"))
    named = he.join(allep.select("episode_id"), on="episode_id").group_by(["podcast_id", "name_normalized"]).agg(
        pl.col("episode_id").n_unique().alias("named_eps"))
    # all single-host episodes (before one-per-week thinning) for the share statistic
    k = cfg["p1"]["min_weeks_pass"]
    hosts = single.group_by(["podcast_id", "name_normalized"]).agg(
        pl.col("week").n_unique().alias("weeks"), pl.col("host_word_proportion").median().alias("share")
    ).filter(pl.col("weeks") >= k).join(tot, on="podcast_id").join(named, on=["podcast_id", "name_normalized"])
    a = cfg["audit"]["confidence_rule"]
    hosts = hosts.with_columns((pl.col("named_eps") / pl.col("show_eps")).alias("coverage")).with_columns(
        pl.when((pl.col("coverage") >= a["coverage_high"]) & (pl.col("share") >= a["host_word_share_high"])).then(pl.lit("high"))
        .when((pl.col("coverage") < a["coverage_low"]) | (pl.col("share") < a["host_word_share_low"])).then(pl.lit("low"))
        .otherwise(pl.lit("medium")).alias("tier")
    )
    # same name qualifying on more than one show: excluded from the pool (no cross-show linking)
    multi = hosts.group_by("name_normalized").agg(pl.col("podcast_id").n_unique().alias("s")).filter(pl.col("s") > 1)
    hosts = hosts.filter(~pl.col("name_normalized").is_in(multi["name_normalized"].implode()))
    return hosts, single


def pick_weeks(weeks: list, n: int) -> list:
    n = min(n, len(weeks))
    idx = sorted({round(i * (len(weeks) - 1) / (n - 1)) for i in range(n)})
    return [weeks[i] for i in idx]


def run(root: Path):
    cfg = load_cfg(root)
    c, a = cfg["cohort"], cfg["audit"]
    rng = random.Random(c["seed"])
    hosts, single = eligible_hosts(root, cfg)
    pool = sorted(hosts.rows(named=True), key=lambda r: (r["podcast_id"], r["name_normalized"]))
    # pilot: shuffle, then first host per show
    order = pool[:]
    rng.shuffle(order)
    seen, pilot = set(), []
    for r in order:
        if r["podcast_id"] in seen:
            continue
        seen.add(r["podcast_id"])
        pilot.append(r)
        if len(pilot) == c["pilot_hosts"]:
            break
    keys = {}  # (kind, corpus id) -> study key

    def key(kind, cid, prefix):
        if (kind, cid) not in keys:
            keys[(kind, cid)] = prefix + secrets.token_hex(5)
        return keys[(kind, cid)]

    eps_of = {}
    for r in single.select("podcast_id", "name_normalized", "week", "episode_id", "d").rows(named=True):
        eps_of.setdefault((r["podcast_id"], r["name_normalized"]), []).append(r)
    start = dt.date.fromisoformat(cfg["p1"]["window_start"])
    rows = []
    for h in pilot:
        lst = sorted(eps_of[(h["podcast_id"], h["name_normalized"])], key=lambda r: r["week"])
        n = rng.randint(c["pilot_min_episodes"], c["pilot_max_episodes"])
        hk, sk = key("host", (h["podcast_id"], h["name_normalized"]), "H"), key("show", h["podcast_id"], "S")
        for e in pick_weeks(lst, n):
            rows.append((sk, hk, key("episode", e["episode_id"], "E"), e["week"], (e["d"] - start).days, h["tier"]))
    # audit draw: one link (two episodes of one host) per host; pilot hosts first within each tier
    pilot_ids = {(h["podcast_id"], h["name_normalized"]) for h in pilot}
    links = []
    for tier, quota in a["strata_quota"].items():
        p_t = [h for h in pilot if h["tier"] == tier]
        o_t = [h for h in pool if h["tier"] == tier and (h["podcast_id"], h["name_normalized"]) not in pilot_ids]
        rng.shuffle(p_t); rng.shuffle(o_t)
        for h in (p_t + o_t)[:quota]:
            lst = eps_of[(h["podcast_id"], h["name_normalized"])]
            e1, e2 = sorted(rng.sample(lst, 2), key=lambda r: r["episode_id"])
            hk = key("host", (h["podcast_id"], h["name_normalized"]), "H")
            links.append((tier, hk, key("episode", e1["episode_id"], "E"), key("episode", e2["episode_id"], "E"),
                          "pilot" if (h["podcast_id"], h["name_normalized"]) in pilot_ids else "other"))
    rng.shuffle(links)
    (root / "data/derived").mkdir(parents=True, exist_ok=True)
    (root / "data/private").mkdir(parents=True, exist_ok=True)
    with open(root / "data/derived/pilot_cohort.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["show_key", "host_key", "episode_key", "week", "day_offset", "confidence_tier"]); w.writerows(rows)
    kp = root / c["key_map"]
    with open(kp, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["kind", "study_key", "corpus_id", "host_name_normalized"])
        for (kind, cid), k in keys.items():
            if kind == "host":
                w.writerow([kind, k, cid[0], cid[1]])
            else:
                w.writerow([kind, k, cid, ""])
    os.chmod(kp, 0o600)
    ep = root / c["pilot_exclusion"]
    with open(ep, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["show_key"])
        for sk in sorted({r[0] for r in rows}): w.writerow([sk])
    os.chmod(ep, 0o600)
    with open(root / "pilot/identity_audit_draw.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["link_id", "confidence_tier", "host_key", "episode_key_a", "episode_key_b", "in_pilot_cohort"])
        for i, l in enumerate(links, 1):
            w.writerow([f"L{i:03d}", l[0], l[1], l[2], l[3], l[4] == "pilot"])
    return pilot, rows, links


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(Path(__file__).resolve().parents[1]))
    pilot, rows, links = run(Path(ap.parse_args().root))
    print("pilot hosts", len(pilot), "episodes", len(rows), "links", len(links))
