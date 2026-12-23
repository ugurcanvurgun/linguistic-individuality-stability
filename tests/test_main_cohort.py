"""Main cohort rules on synthetic metadata frames (no real ids, no text)."""
import csv
import datetime as dt
import os
import stat
import sys
from pathlib import Path
import polars as pl
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import main_cohort as mc
def eps(pid, name, n_weeks, nms, gw=0, start_id=0, offset=0):
    return [dict(podcast_id=pid, name_normalized=name, week=w + offset, d=dt.date(2020, 5, 1) + dt.timedelta(days=7 * (w + offset)),
                 episode_id=f"{pid}{name}{start_id + w}", num_main_speakers=nms, guest_word_count=gw) for w in range(n_weeks)]
def frame(rows):
    return pl.DataFrame(rows)
def test_typing_and_min_weeks_and_other_dropped():
    rows = (eps("p1", "a", 3, 1) + eps("p2", "b", 2, 1) + eps("p3", "c", 3, 2, gw=300) + eps("p4", "d", 3, 2, gw=299) + eps("p5", "e", 3, 3, gw=500))
    c = mc.cohort_episodes(frame(rows), set())
    assert set(c["podcast_id"].unique()) == {"p1", "p3"}
    assert set(c.filter(pl.col("podcast_id") == "p3")["etype"]) == {"guest"}
def test_one_episode_per_host_week_type_earliest_and_types_separate():
    rows = eps("p1", "a", 3, 1) + eps("p1", "a", 3, 1, start_id=10)                  # two episodes each week
    rows[3]["d"] = rows[0]["d"] - dt.timedelta(days=1)                              # a duplicate earlier in week 0 (same week)
    rows += eps("p1", "a", 3, 2, gw=400, start_id=20)                              # guest episodes in the same weeks
    c = mc.cohort_episodes(frame(rows), set())
    assert c.filter(pl.col("etype") == "solo").height == 3 and c.filter(pl.col("etype") == "guest").height == 3
    assert c.filter((pl.col("etype") == "solo") & (pl.col("week") == 0))["episode_id"][0].endswith("10")
    h = mc.host_type_table(c)
    assert h.height == 1 and h["solo"][0] and h["guest"][0]
def test_pilot_shows_excluded_whole_show():
    rows = eps("p1", "a", 3, 1) + eps("p1", "z", 3, 1) + eps("p2", "b", 3, 1)
    c = mc.cohort_episodes(frame(rows), {"p1"})
    assert set(c["podcast_id"]) == {"p2"}
def test_ladder_counts_and_stop_share():
    rows = []
    for i in range(10):
        rows += eps("pA", f"s{i}", 3, 1) + eps("pA", f"g{i}", 3, 2, gw=500)        # category X: 10 solo, 10 guest
    for i in range(9):
        rows += eps("pB", f"s{i}", 3, 1) + eps("pB", f"g{i}", 3, 2, gw=500)        # category Y: 9 and 9 (not enough)
    c = mc.cohort_episodes(frame(rows), set())
    per, nq, nh = mc.ladder_counts(mc.host_type_table(c), {"pA": "X", "pB": "Y"}, 10)
    assert nh == 38 and nq == 20
    q = dict(zip(per["cat"], per["qualifies"]))
    assert q == {"X": True, "Y": False}
    assert mc.category_keys(per) == {"X": "K01", "Y": "K02"}                         # X has more hosts
    assert 2 * nq >= nh                                                              # >= half: no stop
def test_assign_keys_random_reused_and_private(tmp_path):
    km = tmp_path / "key_map.csv"
    km.write_text("kind,study_key,corpus_id,host_name_normalized\nhost,Hold,p1,a\nshow,Sold,p1,\n")
    os.chmod(km, 0o644)
    c = mc.cohort_episodes(frame(eps("p1", "a", 3, 1) + eps("p2", "b", 3, 1)), set())
    k1 = mc.assign_keys(c, km)
    assert k1["host"][("p1", "a")] == "Hold" and k1["show"]["p1"] == "Sold"       # existing keys reused
    assert k1["host"][("p2", "b")].startswith("H") and len(k1["host"][("p2", "b")]) == 11
    n = len(list(csv.reader(open(km))))
    k2 = mc.assign_keys(c, km)
    assert k2 == k1 and len(list(csv.reader(open(km)))) == n                       # idempotent
    assert stat.S_IMODE(os.stat(km).st_mode) == 0o600
    assert len({v for d in k1.values() for v in d.values()}) == sum(len(d) for d in k1.values())
