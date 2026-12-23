"""Main-study cohorts from METADATA ONLY (no text, no feature values). Study 1 main pipeline, FEAT-001.
Usage: .venv/bin/python src/main_cohort.py            exit 0 ok; exit 3 if fewer than half of the SPoRC cohort hosts qualify for the ladder
SPoRC cohort: hosts of the eligible single-host episodes (audit_sporc.episode_flow: pinned week window, English, not trailer/ad, not scripted,
  one named host, >= min_host_words) with >= 3 distinct publication weeks of SOLO episodes (1 main speaker) or >= 3 weeks of GUEST episodes
  (2 main speakers and >= 300 guest words), as e2e_pilot.build_sporc types them. Episode type is assigned first; then one episode per
  (host, week, type), the earliest by date, ties by smallest episode_id. The 50 pilot SHOWS (data/private/pilot_exclusion_list.csv, show level)
  are excluded. This order and exclusion reproduce the research-plan counts (1,279 solo / 593 guest / 12 both); the other order does not.
Ladder (configs/study.yaml setting_ladder): category = primary_category of the show; a category qualifies with >= min_hosts_per_type solo hosts and
  >= min_hosts_per_type guest hosts. Written as counts by category study key K01.. (private map data/private/category_key_map.csv).
CANDOR cohort counts: src/candor/run_v2_gates.cohort_and_kept (>= 900 own words per call, >= 2 eligible calls, pilot set-aside people removed).
Writes: data/derived/main_cohort_sporc.csv (keys, type, week, day offset, category key), outputs/tables/cohort_flow.csv,
  outputs/tables/ladder_qualifying.csv (numbers and keys only), new random keys appended to data/private/key_map.csv (mode 600).
"""
from __future__ import annotations
import csv
import datetime as dt
import os
import secrets
import sys
from pathlib import Path
import polars as pl
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "candor"))
from audit_sporc import episode_flow, load_cfg  # noqa: E402
GUEST_MIN_WORDS = 300
STOP_CODE = 3


def type_episodes(single: pl.DataFrame) -> pl.DataFrame:
    """Add column etype (solo / guest / other) from num_main_speakers and guest_word_count (as e2e_pilot.build_sporc)."""
    solo = pl.col("num_main_speakers") == 1
    guest = (pl.col("num_main_speakers") == 2) & (pl.col("guest_word_count").fill_null(0) >= GUEST_MIN_WORDS)
    return single.with_columns(pl.when(solo).then(pl.lit("solo")).when(guest).then(pl.lit("guest")).otherwise(pl.lit("other")).alias("etype"))


def cohort_episodes(single: pl.DataFrame, pilot_shows: set, min_weeks: int = 3) -> pl.DataFrame:
    """single: eligible host-episodes with podcast_id, name_normalized, week, d, episode_id, num_main_speakers, guest_word_count.
    Returns the cohort episodes: type first, pilot shows removed, one episode per (host, week, type), hosts with >= min_weeks weeks of a type."""
    t = type_episodes(single).filter((pl.col("etype") != "other") & ~pl.col("podcast_id").is_in(sorted(pilot_shows)))
    t = t.sort(["podcast_id", "name_normalized", "etype", "week", "d", "episode_id"]).unique(
        subset=["podcast_id", "name_normalized", "etype", "week"], keep="first", maintain_order=True)
    n = t.group_by(["podcast_id", "name_normalized", "etype"]).agg(pl.col("week").n_unique().alias("w")).filter(pl.col("w") >= min_weeks)
    return t.join(n.select("podcast_id", "name_normalized", "etype"), on=["podcast_id", "name_normalized", "etype"])


def host_type_table(coh: pl.DataFrame) -> pl.DataFrame:
    """One row per host: solo (bool), guest (bool)."""
    return (coh.group_by(["podcast_id", "name_normalized"])
            .agg((pl.col("etype") == "solo").any().alias("solo"), (pl.col("etype") == "guest").any().alias("guest")))


def ladder_counts(hosts: pl.DataFrame, category: dict, min_hosts: int = 10):
    """hosts: host_type_table; category: podcast_id -> category label. Returns (per-category counts frame, qualifying host count, host total)."""
    h = hosts.with_columns(pl.col("podcast_id").replace_strict(category, default=None).alias("cat")).filter(pl.col("cat").is_not_null())
    per = (h.group_by("cat").agg(pl.col("solo").sum().alias("solo_hosts"), pl.col("guest").sum().alias("guest_hosts"),
                                 pl.len().alias("hosts"), (pl.col("solo") & pl.col("guest")).sum().alias("both_hosts"))
           .with_columns(((pl.col("solo_hosts") >= min_hosts) & (pl.col("guest_hosts") >= min_hosts)).alias("qualifies")))
    nq = int(per.filter(pl.col("qualifies"))["hosts"].sum()) if per.height else 0
    return per, nq, hosts.height


def category_keys(per: pl.DataFrame) -> dict:
    """K01.. in order of decreasing host count (ties by label); deterministic."""
    order = per.sort(["hosts", "cat"], descending=[True, False])["cat"].to_list()
    return {c: f"K{i + 1:02d}" for i, c in enumerate(order)}


def _new_key(prefix: str, used: set) -> str:
    while True:
        k = prefix + secrets.token_hex(5)
        if k not in used:
            used.add(k)
            return k


def assign_keys(coh: pl.DataFrame, km_path: Path) -> dict:
    """Study keys for hosts, shows and episodes; reuses keys already in the key map, appends new random ones (mode 600)."""
    existing = {}
    used = set()
    with open(km_path) as f:
        for r in csv.DictReader(f):
            used.add(r["study_key"])
            existing[(r["kind"], r["corpus_id"], r["host_name_normalized"] if r["kind"] == "host" else "")] = r["study_key"]
    new = []
    out = {"host": {}, "show": {}, "episode": {}}

    def get(kind, cid, name, prefix):
        k = (kind, cid, name)
        if k not in existing:
            existing[k] = _new_key(prefix, used)
            new.append((kind, existing[k], cid, name))
        return existing[k]

    for r in coh.select("podcast_id", "name_normalized", "episode_id").iter_rows(named=True):
        out["host"][(r["podcast_id"], r["name_normalized"])] = get("host", r["podcast_id"], r["name_normalized"], "H")
        out["show"][r["podcast_id"]] = get("show", r["podcast_id"], "", "S")
        out["episode"][r["episode_id"]] = get("episode", r["episode_id"], "", "E")
    if new:
        with open(km_path, "a", newline="") as f:
            csv.writer(f).writerows(new)
    os.chmod(km_path, 0o600)
    return out


def write_csv(path: Path, header, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def sporc_main(root: Path = ROOT):
    cfg = load_cfg(root)
    lad = cfg["setting_ladder"]
    meta = root / cfg["sporc"]["local_dir"] / "metadata"
    ec = pl.read_parquet(meta / "episode_catalog.parquet")
    em = pl.read_parquet(meta / "episode_metrics.parquet")
    he = pl.read_parquet(meta / "host_episode_index.parquet")
    pcat = pl.read_parquet(meta / "podcast_catalog.parquet", columns=["podcast_id", lad["category_field"]])
    steps, single = episode_flow(ec, em, he, cfg)
    single = single.join(em.select("episode_id", "guest_word_count"), on="episode_id", how="left")
    km = pl.read_csv(root / cfg["cohort"]["key_map"], schema_overrides={"host_name_normalized": pl.String})
    excl = set(pl.read_csv(root / cfg["cohort"]["pilot_exclusion"])["show_key"].to_list())
    pilot_shows = set(km.filter((pl.col("kind") == "show") & pl.col("study_key").is_in(sorted(excl)))["corpus_id"].to_list())
    coh = cohort_episodes(single, pilot_shows, lad["min_weeks"])
    hosts = host_type_table(coh)
    category = dict(zip(pcat["podcast_id"], pcat[lad["category_field"]]))
    per, nq, nh = ladder_counts(hosts, category, lad["min_hosts_per_type"])
    ckeys = category_keys(per)
    counts = dict(solo=int(hosts["solo"].sum()), guest=int(hosts["guest"].sum()), both=int((hosts["solo"] & hosts["guest"]).sum()),
                  hosts=nh, episodes=coh.height, shows=coh["podcast_id"].n_unique(), pilot_shows_excluded=len(pilot_shows),
                  categories=per.height, categories_qualifying=int(per["qualifies"].sum()), hosts_qualifying=nq,
                  hosts_qualifying_solo=int(per.filter(pl.col("qualifies"))["solo_hosts"].sum()),
                  hosts_qualifying_guest=int(per.filter(pl.col("qualifies"))["guest_hosts"].sum()))
    return coh, per, ckeys, category, steps, counts


def candor_main():
    import run_v2_gates as g
    _, _, el = g.cohort_and_kept()
    n = el.group_by("uid").len()
    return dict(person_calls=el.height, calls=el["cid"].n_unique(), people_2plus=int(n.filter(pl.col("len") >= 2).height),
                people_3plus=int(n.filter(pl.col("len") >= 3).height))


def main(root: Path = ROOT):
    cfg = load_cfg(root)
    start = dt.date.fromisoformat(cfg["p1"]["window_start"])
    coh, per, ckeys, category, steps, c = sporc_main(root)
    keys = assign_keys(coh, root / cfg["cohort"]["key_map"])
    pk = root / "data/private/category_key_map.csv"
    pk.parent.mkdir(parents=True, exist_ok=True)
    write_csv(pk, ["category_key", "category"], [(v, k) for k, v in sorted(ckeys.items(), key=lambda x: x[1])])
    os.chmod(pk, 0o600)
    rows = []
    for r in coh.sort(["podcast_id", "name_normalized", "etype", "week"]).iter_rows(named=True):
        cat = category.get(r["podcast_id"])
        rows.append((keys["show"][r["podcast_id"]], keys["host"][(r["podcast_id"], r["name_normalized"])], keys["episode"][r["episode_id"]],
                     r["etype"], r["week"], (r["d"] - start).days, ckeys.get(cat, "")))
    write_csv(root / "data/derived/main_cohort_sporc.csv",
              ["show_key", "host_key", "episode_key", "etype", "week", "day_offset", "category_key"], rows)
    lq = sorted((ckeys[r["cat"]], r["solo_hosts"], r["guest_hosts"], r["both_hosts"], r["hosts"], int(r["qualifies"]))
                for r in per.iter_rows(named=True))
    write_csv(root / "outputs/tables/ladder_qualifying.csv", ["category_key", "solo_hosts", "guest_hosts", "both_hosts", "hosts", "qualifies"], lq)
    cand = candor_main()
    flow = [("sporc", "step_" + s, n) for s, n in steps]
    flow += [("sporc_cohort", k, v) for k, v in c.items()]
    flow += [("candor_cohort", k, v) for k, v in cand.items()]
    write_csv(root / "outputs/tables/cohort_flow.csv", ["level", "step", "count"], flow)
    for lvl, k, v in flow:
        if lvl != "sporc":
            print(lvl, k, v)
    cohort_hosts, qual = c["hosts"], c["hosts_qualifying"]
    print("share of cohort hosts in qualifying categories:", round(qual / cohort_hosts, 3))
    return 0 if 2 * qual >= cohort_hosts else STOP_CODE


if __name__ == "__main__":
    sys.exit(main())
