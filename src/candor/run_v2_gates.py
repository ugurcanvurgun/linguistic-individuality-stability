"""Re-pilot v2 gates R2 (speech rate, valid channel mapping only) and R3 (250-word minute windows) for CANDOR.
Run: .venv/bin/python src/candor/run_v2_gates.py {speech_rate|windows} [--repeat N]
Outputs counts and summary numbers only (pilot_v2/speech_rate_gate.csv, pilot_v2/window_resolution.csv).
FIXED RULES (written before any value was computed; the analysis plan, R2 and R3)
Cohort: people with >=2 eligible calls (>=900 own words after trimming), pilot set-aside people excluded.
Tokens: spaCy en_core_web_sm tagger; word token = has a letter/digit, not a clitic piece; PROPN excluded (no redaction).
R2: valid calls = channel->speaker mapping rule of pilot 1 (2 channels, each >=50 matched words, >=80% pure, distinct).
  Own words = own-channel ASR words (non-PROPN) between first kept and last kept main turn; speaking time = merged own-word
  intervals, pauses up to 1.0 s bridged. Plausible person-call: 60 < rate <= 350 (registry range). Pass: median in [120,220],
  max <= 350 and >=99% plausible.
R3: windows = 250 consecutive non-PROPN own main-turn words (first transcript turn and trimmed turns dropped, backchannels
  excluded), minute tag = time of the middle word (linear within each sentence part), 3-minute bins. Pass: >=90% of eligible
  person-calls have >=4 windows; tags strictly increase within every person-call; the last bin with >=50 people (people
  counted by >=1 window in the bin, bins counted from 0 while >=50) ends at or after the median person-call's last window tag.
"""
from __future__ import annotations
import csv
import json
import multiprocessing as mp
import subprocess
import sys
import time
import zipfile
from pathlib import Path
import numpy as np
import polars as pl
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import core  # noqa: E402
import run_step2 as s2  # noqa: E402
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))
import study_paths  # noqa: E402
D = ROOT / "data/candor"
OUT = ROOT / "pilot_v2"
CLITICS = {"n't", "'s", "'m", "'re", "'ve", "'ll", "'d"}
GAP_S = 1.0
WIN = 250
BIN_MIN = 3.0
MIN_PEOPLE_BIN = 50
RATE_LO, RATE_HI = 60.0, 350.0
_nlp = None


def merged_time(intervals, gap=GAP_S):
    """Total time of intervals (start, end) sorted by start, bridging gaps <= gap."""
    tot, cur = 0.0, None
    for a, b in sorted(intervals):
        if cur is None:
            cur = [a, b]
        elif a - cur[1] <= gap:
            cur[1] = max(cur[1], b)
        else:
            tot += cur[1] - cur[0]
            cur = [a, b]
    return tot + (cur[1] - cur[0] if cur else 0.0)


def word_flags(doc):
    """Per word token (not clitic piece, has alnum): True if kept (not PROPN)."""
    return [t.pos_ != "PROPN" for t in doc if any(c.isalnum() for c in t.text) and t.text.lower() not in CLITICS]


def window_tags(parts, win=WIN):
    """parts: list of (flags, start_s, stop_s). Returns minute tags (middle word) of consecutive win-word windows."""
    times = []
    for flags, s, e in parts:
        m = len(flags)
        for j, ok in enumerate(flags):
            if ok:
                times.append(s + (j + 0.5) / m * (e - s))
    return [times[k * win + win // 2] / 60.0 for k in range(len(times) // win)]


def bin_counts(person_minutes, bin_min=BIN_MIN):
    """person_minutes: iterable of (person, minute). Returns {bin: n distinct people}."""
    seen: dict = {}
    for p, m in person_minutes:
        seen.setdefault(int(m // bin_min), set()).add(p)
    return {b: len(v) for b, v in seen.items()}


def last_bin_used(counts, min_people=MIN_PEOPLE_BIN):
    """Last bin index b such that bins 0..b all have >= min_people (None if bin 0 fails)."""
    b = -1
    while counts.get(b + 1, 0) >= min_people:
        b += 1
    return b if b >= 0 else None


def init_worker():
    global _nlp
    import spacy
    _nlp = spacy.load("en_core_web_sm", disable=["parser", "ner", "lemmatizer"])


def task_rate(t):
    key, text, speak_s = t
    n = sum(word_flags(_nlp(text)))
    return key, n, speak_s


def task_windows(t):
    key, parts = t
    out = []
    for text_list, s, e in parts:
        out.append((word_flags(_nlp(text_list)), s, e))
    return key, window_tags(out)


def free_gb():
    out = subprocess.run(["vm_stat"], capture_output=True, text=True).stdout
    page = int(out.split("page size of ")[1].split(" ")[0])
    d = {l.split(":")[0]: int(l.split(":")[1].strip(" .")) for l in out.splitlines()[1:] if ":" in l and l.split(":")[1].strip(" .").isdigit()}
    return (d.get("Pages free", 0) + d.get("Pages inactive", 0)) * page / 1e9


def workers():
    import re
    txt = (ROOT / "configs/study.yaml").read_text()
    w = int(re.search(r"parallel:.*?workers:\s*(\d+)", txt, re.S).group(1))
    mn = float(re.search(r"min_free_gb:\s*([\d.]+)", txt).group(1))
    return min(w, 6), mn


def wait_memory(min_gb, polls=20):
    for _ in range(polls):
        if free_gb() >= min_gb:
            return
        time.sleep(30)


def cohort_and_kept():
    surv, rev, tt = s2.load()
    pk, ck = {}, {}
    pc, cv, dropped = s2.process(surv, rev, tt, pk, ck)
    pc = pc.with_columns((pl.col("own") >= core.MIN_OWN_WORDS).alias("elig"))
    setaside = set(pl.read_csv(ROOT / "data/private/candor_pilot_set_aside.csv")["corpus_user_id"].to_list())
    el = pc.filter(pl.col("elig") & ~pl.col("uid").is_in(list(setaside)))
    n = el.group_by("uid").len().filter(pl.col("len") >= 2)
    el = el.filter(pl.col("uid").is_in(n["uid"].to_list()))
    return tt, dropped, el


def write_csv(path, rows):
    OUT.mkdir(exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["metric", "value", "threshold", "result"])
        w.writerows(rows)


def run_speech_rate(repeat):
    t0 = time.time()
    nw, mn = workers()
    tt, dropped, el = cohort_and_kept()
    elig = {(r["cid"], r["uid"]) for r in el.iter_rows(named=True)}
    elig_calls = {c for c, _ in elig}
    prim = tt.filter(pl.col("is_primary")).select("conversation_id", "turn_id", "speaker", "t0", "t1")
    spans = {k[0]: g.sort("t0") for k, g in prim.group_by("conversation_id")}
    z = study_paths.open_candor_raw(ROOT)
    stats = dict(calls_elig=len(elig_calls), calls_valid=0, calls_invalid=0, pc_valid=0, pc_invalid=0)

    def gen():
        for name in z.namelist():
            if not name.endswith(".json"):
                continue
            cid = name.split("--")[0].split("/")[-1]
            if cid not in elig_calls or cid not in spans:
                continue
            items = json.loads(z.read(name))["results"]["items"]
            words = [i for i in items if i["type"] == "pronunciation" and i.get("start_time") and i.get("end_time")]
            sp = spans[cid]
            st, en, spk = sp["t0"].to_numpy(), sp["t1"].to_numpy(), sp["speaker"].to_list()
            votes: dict = {}
            for i in words:
                mid = (float(i["start_time"]) + float(i["end_time"])) / 2
                j = int(np.searchsorted(st, mid, side="right")) - 1
                if j >= 0 and mid <= en[j]:
                    votes.setdefault(i["channel_label"], {}).setdefault(spk[j], 0)
                    votes[i["channel_label"]][spk[j]] += 1
            chosen, good = {}, len(votes) == 2 and len(words) > 0
            if good:
                for ch, v in votes.items():
                    tot = sum(v.values())
                    top = max(v, key=v.get)
                    chosen[ch] = top
                    if tot < 50 or v[top] / tot < 0.8:
                        good = False
                good = good and len(set(chosen.values())) == 2
            n_pc = sum(1 for c, _ in elig if c == cid)
            if not good:
                stats["calls_invalid"] += 1
                stats["pc_invalid"] += n_pc
                continue
            stats["calls_valid"] += 1
            kept = sp.filter(~pl.col("turn_id").is_in(list(dropped[cid])))
            if kept.height == 0:
                continue
            lo, hi = float(kept["t0"].min()), float(kept["t1"].max())
            for ch, u in chosen.items():
                if (cid, u) not in elig:
                    continue
                stats["pc_valid"] += 1
                ws = [i for i in words if i["channel_label"] == ch and lo <= float(i["start_time"]) <= hi]
                ivs = [(float(i["start_time"]), float(i["end_time"])) for i in ws]
                txt = " ".join(i["alternatives"][0]["content"] for i in ws)
                yield (cid, u), txt, merged_time(ivs)

    wait_memory(mn)
    rates = []
    with mp.Pool(nw, initializer=init_worker) as pool:
        for key, n, sp_s in pool.imap_unordered(task_rate, gen(), chunksize=4):
            if sp_s > 0:
                rates.append(60.0 * n / sp_s)
    r = np.array(rates)
    plaus = float(((r > RATE_LO) & (r <= RATE_HI)).mean())
    med, mx = float(np.median(r)), float(r.max())
    ok = 120 <= med <= 220 and mx <= 350 and plaus >= 0.99
    pc_all = stats["pc_valid"] + stats["pc_invalid"]
    rows = [
        ("repeat_number", repeat, "", ""),
        ("main_cohort_eligible_calls", stats["calls_elig"], "", ""),
        ("calls_valid_mapping", stats["calls_valid"], "", ""),
        ("calls_invalid_mapping_excluded", stats["calls_invalid"], "", ""),
        ("exclusion_share_calls", round(stats["calls_invalid"] / stats["calls_elig"], 4), "", ""),
        ("valid_person_calls", len(r), "", ""),
        ("excluded_person_calls_invalid_mapping", stats["pc_invalid"], "", ""),
        ("exclusion_share_person_calls", round(stats["pc_invalid"] / pc_all, 4), "", ""),
        ("speech_rate_median_words_per_min", round(med, 2), "120-220", "PASS" if 120 <= med <= 220 else "FAIL"),
        ("speech_rate_p01", round(float(np.quantile(r, 0.01)), 2), "", ""),
        ("speech_rate_p99", round(float(np.quantile(r, 0.99)), 2), "", ""),
        ("speech_rate_max_words_per_min", round(mx, 2), "<=350", "PASS" if mx <= 350 else "FAIL"),
        ("share_plausible_60_to_350", round(plaus, 4), ">=0.99", "PASS" if plaus >= 0.99 else "FAIL"),
        ("R2_overall", "", "", "PASS" if ok else "FAIL"),
        ("runtime_seconds", round(time.time() - t0), "", ""),
    ]
    write_csv(OUT / "speech_rate_gate.csv", rows)
    print({k: v for k, v, _, _ in rows})


def run_windows(repeat):
    t0 = time.time()
    nw, mn = workers()
    tt, dropped, el = cohort_and_kept()
    elig = {(r["cid"], r["uid"]) for r in el.iter_rows(named=True)}
    elig_calls = {c for c, _ in elig}
    prim = (tt.filter(pl.col("is_primary") & pl.col("conversation_id").is_in(list(elig_calls)))
            .sort(["conversation_id", "turn_id"]))
    first_turn = {k[0]: int(g["turn_id"].min()) for k, g in prim.group_by("conversation_id")}

    def gen():
        cur, parts = None, {}
        for r in prim.iter_rows(named=True):
            cid, u = r["conversation_id"], r["speaker"]
            if (cid, u) not in elig or r["turn_id"] in dropped[cid] or r["turn_id"] == first_turn[cid]:
                continue
            if not r["start"] or not r["stop"]:
                continue
            # one turn = one timed span (start/stop lists have one entry per primary turn); words spread linearly
            parts.setdefault((cid, u), []).append((core.clean(r["utterance"]), r["start"][0], r["stop"][-1]))
        for key in elig:
            yield key, parts.get(key, [])

    wait_memory(mn)
    tags = {}
    with mp.Pool(nw, initializer=init_worker) as pool:
        for key, tg in pool.imap_unordered(task_windows, gen(), chunksize=4):
            tags[key] = tg
    n_pc = len(elig)
    nwin = np.array([len(tags.get(k, [])) for k in elig])
    share4 = float((nwin >= 4).mean())
    bad_order = sum(1 for tg in tags.values() if any(b <= a for a, b in zip(tg, tg[1:])))
    pm = [(u, m) for (c, u), tg in tags.items() for m in tg]
    counts = bin_counts(pm)
    lb = last_bin_used(counts)
    last_tags = [tg[-1] for tg in tags.values() if tg]
    med_last = float(np.median(last_tags))
    lb_end = None if lb is None else (lb + 1) * BIN_MIN
    ok_bin = lb is not None and counts[lb] >= MIN_PEOPLE_BIN and lb_end >= med_last
    ok = share4 >= 0.90 and bad_order == 0 and ok_bin
    rows = [
        ("repeat_number", repeat, "", ""),
        ("eligible_person_calls", n_pc, "", ""),
        ("people", len({u for _, u in elig}), "", ""),
        ("windows_total", int(nwin.sum()), "", ""),
        ("windows_per_person_call_median", float(np.median(nwin)), "", ""),
        ("windows_per_person_call_p10", float(np.quantile(nwin, 0.1)), "", ""),
        ("share_person_calls_4plus_windows", round(share4, 4), ">=0.90", "PASS" if share4 >= 0.90 else "FAIL"),
        ("person_calls_with_nonincreasing_minute_tags", bad_order, "0", "PASS" if bad_order == 0 else "FAIL"),
        ("median_last_window_minute", round(med_last, 2), "", ""),
        ("last_bin_with_50plus_people_start_minute", None if lb is None else lb * BIN_MIN, "", ""),
        ("last_bin_with_50plus_people_end_minute", lb_end, ">=median_last_window_minute", "PASS" if ok_bin else "FAIL"),
        ("people_in_last_bin_used", None if lb is None else counts[lb], ">=50", "PASS" if ok_bin else "FAIL"),
    ] + [(f"people_in_bin_{int(b*BIN_MIN)}_{int((b+1)*BIN_MIN)}min", counts[b], "", "") for b in sorted(counts) if b <= (lb or 0) + 2]
    rows += [("R3_overall", "", "", "PASS" if ok else "FAIL"), ("runtime_seconds", round(time.time() - t0), "", "")]
    write_csv(OUT / "window_resolution.csv", rows)
    print({k: v for k, v, _, _ in rows})


if __name__ == "__main__":
    rep = int(sys.argv[sys.argv.index("--repeat") + 1]) if "--repeat" in sys.argv else 0
    {"speech_rate": run_speech_rate, "windows": run_windows}[sys.argv[1]](rep)
