"""Feature windows for the main-study pipeline (FEAT-001): 250-, 500- and 1000-word windows with minute tags and stretch positions.
Usage   .venv/bin/python src/build_windows.py --cohort pilot [--turn-model naturalturn|audiophile]
        (--cohort main is run only by scripts/run_main.sh at main-run time; it is never run while building the pipeline)
Cohorts  pilot: the 50 set-aside CANDOR people (data/private/candor_pilot_set_aside.csv) and the 50 pilot hosts (data/derived/pilot_cohort.csv,
         text in data/audit_cache). main: run_v2_gates.cohort_and_kept (CANDOR) and data/derived/main_cohort_sporc.csv (text in
         data/turns_cache_main).
Windows  as src/e2e_features.py: exactly N consecutive non-PROPN own words, minute tag = middle word. New here: size 1000 and column `pos` =
         stretch position (1st, 2nd, 3rd window of the call or episode, counted within each window size).
Turn model  naturalturn (default): 16 CANDOR features (speech rate needs word times; assent_rate = assent words per 100 words of the stretch,
         word list main.assent_words, author decision 29 Nov 2026) and the 12 SPoRC text features. audiophile (CANDOR only): turn-level text of the
         Audiophile model, 15 features (12 text features, filler rate, um ratio, assent rate); speech rate is absent.
First turn  --include-first-turn (follow-up H, plan 12g; sensitivity only): keeps the first turn of each call (the main run drops it because it can
         include time before the partner arrived). CANDOR naturalturn only; output files carry the suffix _first_turn_included and the window rows
         get `first_turn_words` (words of the stretch that come from the call's first turn). The default path and every main output are unchanged.
Survey   only conversation_id, user_id and date are read (SURVEY_COLUMNS; run_step2.load).
Output   data/derived/{cohort}_candor_windows[_audiophile].parquet, {cohort}_sporc_windows.parquet, {cohort}_build_info[_audiophile].json
         (gitignored; keys, minutes, numbers).
"""
from __future__ import annotations
import argparse
import csv
import json
import multiprocessing as mp
import sys
import time
import zipfile
from pathlib import Path
import numpy as np
import polars as pl
import yaml
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "candor"))
import par  # noqa: E402
import study_paths  # noqa: E402
import e2e_features as ef  # noqa: E402
import e2e_pilot as ep  # noqa: E402  (merged_time, channel_flags, flat, ef_clean; not edited)
DER = ROOT / "data/derived"
SURVEY_COLUMNS = ["conversation_id", "user_id", "date"]
SIZES = (250, 500, 1000)
_nlp = None


def main_cfg():
    return yaml.safe_load((ROOT / "configs/study.yaml").read_text())["main"]


def init_worker():
    global _nlp
    _nlp = ef.load_nlp()


# ----------------------------------------------------------------------------------------------- assent rate (author decision)
def assent_row(words, n, assent_words):
    """The ONE place that defines assent_rate: assent words per 100 words of the n-word stretch (the person's main-turn words, PROPN excluded;
    NaturalTurn backchannel pieces are not main-turn words). `words` = the n word records of one window, `assent_words` = main.assent_words.
    The denominator is the fixed window length, so there is no validity rule."""
    k = sum(1 for w in words if w[0] in assent_words)
    return ef._row(100.0 * k / n, k, n)


# ----------------------------------------------------------------------------------------------- CANDOR
def candor_task(t):
    """One person-call -> window rows at every size. Returns (rows, error_type or None)."""
    try:
        key = t["key"]
        own = ef.tag_parts(_nlp, t["own_parts"])
        audiophile = t["model"] == "audiophile"
        assent = frozenset(t["assent"])
        if not audiophile:
            cw = None
            if t["channel"]:
                ws = t["channel"]
                flags = ep.channel_flags(_nlp, [w[2] for w in ws])
                cw = [(a, b) for (a, b, _), ok in zip(ws, flags) if ok]
        rows = []
        n_first = len(ef.tag_parts(_nlp, t["own_parts"][:1])) if t.get("first_turn_own") else 0
        for n in SIZES:
            for k, w in enumerate(ef.cut_windows(own, n)):
                a, b = w["t_first"], w["t_next"]
                feats = ef.window_features(w["words"], n)
                feats["assent_rate"] = assent_row(w["words"], n, assent)
                if not audiophile:
                    if cw is None:
                        feats["speech_rate"] = ef._row(reason="no_valid_channel_mapping")
                    else:
                        iv = [(s, e) for s, e in cw if a <= s < b]
                        m = ep.merged_time(iv)
                        feats["speech_rate"] = (ef._row(60.0 * len(iv) / m, len(iv), m / 60.0) if m > 0 and len(iv) >= 50
                                                else ef._row(reason="too_little_speech_in_span"))
                row = dict(person=key[0], conv=key[1], partner=key[2], day=key[3], size=n, k=k, pos=k + 1, minute=w["tag_min"])
                if "first_turn_own" in t:         # follow-up H only: the first turn is part of the stream; count the words of this stretch that come from it
                    row["first_turn_words"] = first_turn_words(n_first, k, n)
                rows.append(ep.flat(row, "", feats))
        return rows, None
    except Exception as e:  # counted, never printed with content
        return [], type(e).__name__


def first_turn_words(n_first, k, n):
    """Words of stretch k (n words, cut from the person's word stream) that lie in the first n_first words of the stream (the first turn)."""
    return max(0, min(n_first, (k + 1) * n) - k * n)
def load_candor_cohort(cohort):
    """Returns (tt natural-turn frame, dropped turn ids per call, eligible person-call frame with cid, uid, date, own, pk, ck)."""
    import core
    import run_step2 as s2
    pk, ck = {}, {}
    for r in csv.DictReader(open(ROOT / "data/private/candor_key_map.csv")):
        (pk if r["kind"] == "person" else ck)[r["corpus_id"]] = r["key"]
    if cohort == "pilot":
        surv, rev, tt = s2.load()
        pc, _, dropped = s2.process(surv, rev, tt, pk, ck)
        uids = set(pl.read_csv(ROOT / "data/private/candor_pilot_set_aside.csv")["corpus_user_id"].to_list())
        el = pc.filter(pl.col("uid").is_in(sorted(uids)) & (pl.col("own") >= core.MIN_OWN_WORDS))
    else:
        import run_v2_gates as g
        tt, dropped, el = g.cohort_and_kept()
    return tt, dropped, el, pk, ck


def channel_map(cids, spans, dropped, calls):
    """Channel -> speaker mapping on valid calls only (rule of pilot 1, as e2e_pilot): {(cid, uid): [(start, end, word)]}."""
    chan = {}
    z = study_paths.open_candor_raw(ROOT)
    for name in z.namelist():
        if not name.endswith(".json"):
            continue
        cid = name.split("--")[0].split("/")[-1]
        if cid not in cids or cid not in spans:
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
        good, chosen = len(votes) == 2 and len(words) > 0, {}
        if good:
            for ch, v in votes.items():
                tot = sum(v.values())
                top = max(v, key=v.get)
                chosen[ch] = top
                if tot < 50 or v[top] / tot < 0.8:
                    good = False
            good = good and len(set(chosen.values())) == 2
        if not good:
            continue
        kept = sp.filter(~pl.col("turn_id").is_in(list(dropped[cid])))
        if kept.height == 0:
            continue
        lo, hi = float(kept["t0"].min()), float(kept["t1"].max())
        for ch, u in chosen.items():
            if (cid, u) in calls:
                chan[(cid, u)] = [(float(i["start_time"]), float(i["end_time"]), i["alternatives"][0]["content"])
                                  for i in words if i["channel_label"] == ch and lo <= float(i["start_time"]) <= hi
                                  and i["alternatives"][0]["content"].strip()]
    return chan


def candor_tasks_naturalturn(cohort, include_first_turn=False):
    tt, dropped, el, pk, ck = load_candor_cohort(cohort)
    calls = {(r["cid"], r["uid"]): r["date"] for r in el.iter_rows(named=True)}
    cids = {c for c, _ in calls}
    prim = tt.filter(pl.col("is_primary") & pl.col("conversation_id").is_in(sorted(cids))).sort(["conversation_id", "turn_id"])
    first_turn = {k[0]: int(g["turn_id"].min()) for k, g in prim.group_by("conversation_id")}
    spans = {k[0]: g.sort("t0") for k, g in prim.group_by("conversation_id")}
    speakers, parts, first_own = {}, {}, set()
    for r in prim.iter_rows(named=True):
        c, u = r["conversation_id"], r["speaker"]
        speakers.setdefault(c, set()).add(u)
        is_first = r["turn_id"] == first_turn[c]
        if r["turn_id"] in dropped[c] or (is_first and not include_first_turn) or not r["start"] or not r["stop"]:
            continue
        parts.setdefault((c, u), []).append((ep.ef_clean(r["utterance"]), r["start"][0], r["stop"][-1]))
        if is_first:
            first_own.add((c, u))
    chan = channel_map(cids, spans, dropped, calls)
    if include_first_turn:
        return calls, pk, ck, speakers, parts, chan, first_own
    return calls, pk, ck, speakers, parts, chan


def day_numbers(calls):
    alld = pl.Series(list(calls.values())).str.to_date(strict=False)
    return dict(zip(calls.keys(), (alld - alld.min()).dt.total_days().to_list()))


def candor_tasks(cohort, model, assent, include_first_turn=False):
    if model == "audiophile":
        if include_first_turn:
            raise ValueError("--include-first-turn is for the naturalturn model only")
        return candor_tasks_audiophile(cohort, assent)
    if include_first_turn:
        calls, pk, ck, speakers, parts, chan, first_own = candor_tasks_naturalturn(cohort, True)
    else:
        calls, pk, ck, speakers, parts, chan = candor_tasks_naturalturn(cohort)
    dnum = day_numbers(calls)
    tasks = []
    for (c, u) in sorted(calls):
        other = [s for s in speakers.get(c, set()) if s != u]
        q = other[0] if other else None
        tasks.append(dict(key=(pk[u], ck[c], pk.get(q, "none"), int(dnum[(c, u)])), model="naturalturn", assent=assent,
                          own_parts=parts.get((c, u), []), channel=chan.get((c, u)),
                          **({"first_turn_own": (c, u) in first_own} if include_first_turn else {})))
    return tasks


def candor_tasks_audiophile(cohort, assent):
    """Same people and calls as NaturalTurn; own turn text of the Audiophile model, trimmed by the same rule (annotated call start and end,
    long first or last turn), first transcript turn dropped. Turn-level times only (linear within the turn)."""
    import core
    import run_step2 as s2
    tt, dropped_nt, el, pk, ck = load_candor_cohort(cohort)
    calls = {(r["cid"], r["uid"]): r["date"] for r in el.iter_rows(named=True)}
    cids = sorted({c for c, _ in calls})
    rev = pl.read_csv(s2.D / "annotations/qualitative_review/review.csv", columns=["conversation_id", "true_start_sec", "true_end_sec"])
    revd = {r["conversation_id"]: (r["true_start_sec"], r["true_end_sec"]) for r in rev.iter_rows(named=True)}
    ta = pl.read_parquet(s2.D / "transcripts/transcript_audiophile.parquet",
                         columns=["conversation_id", "turn_id", "speaker", "start", "stop", "utterance"]).filter(
        pl.col("conversation_id").is_in(cids)).sort(["conversation_id", "turn_id"])
    parts, speakers = {}, {}
    for cid, g in ta.group_by("conversation_id", maintain_order=True):
        cid = cid[0]
        rows = g.iter_rows(named=True)
        turns = [(r["turn_id"], r["start"], r["stop"]) for r in g.iter_rows(named=True)]
        ts, te = revd.get(cid, (None, None))
        drop = core.trim_decision(turns, ts, te)["dropped"]
        first = int(g["turn_id"].min())
        for r in rows:
            speakers.setdefault(cid, set()).add(r["speaker"])
            if r["turn_id"] in drop or r["turn_id"] == first or r["start"] is None or r["stop"] is None:
                continue
            parts.setdefault((cid, r["speaker"]), []).append((ep.ef_clean(r["utterance"]), float(r["start"]), float(r["stop"])))
    dnum = day_numbers(calls)
    tasks = []
    for (c, u) in sorted(calls):
        other = [s for s in speakers.get(c, set()) if s != u]
        q = other[0] if other else None
        tasks.append(dict(key=(pk[u], ck[c], pk.get(q, "none"), int(dnum[(c, u)])), model="audiophile", assent=assent,
                          own_parts=parts.get((c, u), []), channel=None))
    return tasks


def run_pool(task_fn, tasks, nw, mn):
    rows, errs = [], 0
    par.wait_memory(mn)
    with mp.Pool(nw, initializer=init_worker) as pool:
        for r, e in pool.imap_unordered(task_fn, par.guarded(iter(tasks), mn), chunksize=2):
            rows += r
            errs += e is not None
    return rows, errs


def build_candor(cohort, model, include_first_turn=False):
    t0 = time.time()
    nw, mn = par.workers()
    assent = sorted(main_cfg()["assent_words"])
    tasks = candor_tasks(cohort, model, assent, include_first_turn)
    rows, errs = run_pool(candor_task, tasks, nw, mn)
    df = pl.DataFrame(rows, infer_schema_length=None)
    suffix = "_audiophile" if model == "audiophile" else ("_first_turn_included" if include_first_turn else "")
    df.write_parquet(DER / f"{cohort}_candor_windows{suffix}.parquet")
    info = dict(person_calls=len(tasks), people=len({t["key"][0] for t in tasks}),
                calls_valid_channel_mapping=sum(1 for t in tasks if t["channel"]), errors=errs, seconds=round(time.time() - t0, 1), workers=nw)
    info.update({f"windows_{n}": int((df["size"] == n).sum()) for n in SIZES})
    return info


# ----------------------------------------------------------------------------------------------- SPoRC
def sporc_task(t):
    try:
        stream = ef.tag_parts(_nlp, t["parts"])
        rows = []
        for n in SIZES:
            for k, w in enumerate(ef.cut_windows(stream, n)):
                feats = ef.window_features(w["words"], n, with_fillers=False)
                row = dict(host=t["host"], episode=t["episode"], etype=t["etype"], day=t["day"], week=t["week"], size=n, k=k, pos=k + 1,
                           minute=w["tag_min"])
                rows.append(ep.flat(row, "", feats))
        return rows, None
    except Exception as e:
        return [], type(e).__name__


def sporc_tasks(cohort):
    import pyarrow.parquet as pq
    from audit_sporc import load_cfg
    from extract_features import normalize
    cfg = load_cfg(ROOT)
    path, cache = ((DER / "pilot_cohort.csv", ROOT / "data/audit_cache") if cohort == "pilot"
                   else (DER / "main_cohort_sporc.csv", ROOT / "data/turns_cache_main"))
    coh = sorted(csv.DictReader(open(path)), key=lambda r: (r["show_key"], r["host_key"], int(r["week"])))
    km = pl.read_csv(ROOT / "data/private/key_map.csv", schema_overrides={"host_name_normalized": pl.String})
    epk = km.filter(pl.col("kind") == "episode")
    ep_id = dict(zip(epk["study_key"], epk["corpus_id"]))
    hk = km.filter(pl.col("kind") == "host")
    hn = dict(zip(hk["study_key"], hk["host_name_normalized"]))
    meta = ROOT / cfg["sporc"]["local_dir"] / "metadata"
    ec = pl.read_parquet(meta / "episode_catalog.parquet", columns=["episode_id", "podcast_id", "num_main_speakers"])
    em = pl.read_parquet(meta / "episode_metrics.parquet", columns=["episode_id", "guest_word_count"])
    info = ec.join(em, on="episode_id", how="left")
    e2p, e2n, e2g = (dict(zip(info["episode_id"], info[c])) for c in ("podcast_id", "num_main_speakers", "guest_word_count"))
    tasks, cached = [], {}
    for r in coh:
        e = ep_id[r["episode_key"]]
        pid = e2p[e]
        if pid not in cached:
            cached.clear()
            cached[pid] = pq.read_table(cache / f"{pid}.parquet").to_pandas()
        t = cached[pid]
        t = t[(t.episode_id == e) & (t.turn_text.str.strip() != "")].sort_values("turn_count")
        t_zero = float(t.start_time.min())
        host = hn[r["host_key"]].lower()
        h = t[t.inferred_speaker_name.str.lower().str.strip() == host]
        n_main, gw = e2n.get(e), e2g.get(e)
        etype = "solo" if n_main == 1 else ("guest" if n_main == 2 and (gw or 0) >= 300 else "other")
        tasks.append(dict(host=r["host_key"], episode=r["episode_key"], etype=etype, day=int(r["day_offset"]), week=int(r["week"]),
                          parts=[(normalize(x.turn_text), float(x.start_time) - t_zero, float(x.end_time) - t_zero) for x in h.itertuples()]))
    return tasks


def build_sporc(cohort):
    t0 = time.time()
    nw, mn = par.workers()
    tasks = sporc_tasks(cohort)
    rows, errs = run_pool(sporc_task, tasks, nw, mn)
    df = pl.DataFrame(rows, infer_schema_length=None)
    df.write_parquet(DER / f"{cohort}_sporc_windows.parquet")
    info = dict(episodes=len(tasks), hosts=len({t["host"] for t in tasks}), solo=sum(t["etype"] == "solo" for t in tasks),
                guest=sum(t["etype"] == "guest" for t in tasks), other=sum(t["etype"] == "other" for t in tasks), errors=errs,
                seconds=round(time.time() - t0, 1), workers=nw)
    info.update({f"windows_{n}": int((df["size"] == n).sum()) for n in SIZES})
    return info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohort", required=True, choices=["pilot", "main"])
    ap.add_argument("--turn-model", default="naturalturn", choices=["naturalturn", "audiophile"])
    ap.add_argument("--include-first-turn", action="store_true", help="follow-up H: keep each call's first turn; CANDOR only; files get the suffix _first_turn_included")
    a = ap.parse_args()
    DER.mkdir(parents=True, exist_ok=True)
    out = {"candor": build_candor(a.cohort, a.turn_model, a.include_first_turn)}
    if a.turn_model == "naturalturn" and not a.include_first_turn:
        out["sporc"] = build_sporc(a.cohort)
    suffix = "_audiophile" if a.turn_model == "audiophile" else ("_first_turn_included" if a.include_first_turn else "")
    (DER / f"{a.cohort}_build_info{suffix}.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out), flush=True)
    return 1 if any(v["errors"] for v in out.values()) else 0


if __name__ == "__main__":
    sys.exit(main())
