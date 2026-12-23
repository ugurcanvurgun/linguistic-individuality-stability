"""Step 2: ingest candor-tabular, key, trim, count own words, evaluate C1-C3, draw cohort, redact.

Single process. Run: .venv/bin/python src/candor/run_step2.py
Outputs: data/candor/derived/*, data/private/*, pilot_candor/{cohort_flow,transcript_fitness,trimming_check,pilot_sessions}.csv
No CANDOR ids or text are written under pilot_candor/.
"""
from __future__ import annotations

import csv
import json
import sys
import time
import zipfile
from datetime import date
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent))
import core  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
import study_paths  # noqa: E402
D = ROOT / "data" / "candor"
PRIV = ROOT / "data" / "private"
DER = D / "derived"
OUT = ROOT / "pilot_candor"
REV = "e8f875b09d8172124d82f0aed49961783adb9b00"


def write_csv(path, header, rows):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def load():
    surv = pl.read_parquet(D / "surveys/survey.parquet", columns=["conversation_id", "user_id", "date"])
    rev = pl.read_csv(D / "annotations/qualitative_review/review.csv", columns=["conversation_id", "true_start_sec", "true_end_sec"])
    tt = pl.read_parquet(
        D / "transcripts/transcript_natural_turn.parquet",
        columns=["conversation_id", "turn_id", "is_primary", "speaker", "start", "stop", "utterance", "utterance_type", "n_words"],
    ).with_columns(
        pl.col("start").list.first().alias("t0"),
        pl.col("stop").list.last().alias("t1"),
    )
    return surv, rev, tt


def ingest_keys(surv):
    kp = PRIV / "candor_key_map.csv"
    pk, ck = {}, {}
    if kp.exists():
        for r in csv.DictReader(open(kp)):
            (pk if r["kind"] == "person" else ck)[r["corpus_id"]] = r["key"]
    pk = core.new_keys(surv["user_id"].to_list(), "P", pk)
    ck = core.new_keys(surv["conversation_id"].to_list(), "C", ck)
    lines = ["kind,corpus_id,key"] + [f"person,{k},{v}" for k, v in sorted(pk.items())] + [f"conversation,{k},{v}" for k, v in sorted(ck.items())]
    core.write_private(str(kp), "\n".join(lines) + "\n")
    return pk, ck


def process(surv, rev, tt, pk, ck):
    revd = {r["conversation_id"]: (r["true_start_sec"], r["true_end_sec"]) for r in rev.iter_rows(named=True)}
    dates = {(r["conversation_id"], r["user_id"]): r["date"] for r in surv.iter_rows(named=True)}
    pc_rows, conv_rows, dropped_by_conv = [], [], {}
    for cid, g in tt.group_by("conversation_id", maintain_order=True):
        cid = cid[0]
        prim = g.filter(pl.col("is_primary"))
        turns = [(r["turn_id"], r["t0"], r["t1"]) for r in prim.iter_rows(named=True)]
        ts, te = revd.get(cid, (None, None))
        dec = core.trim_decision(turns, ts, te)
        dropped = dec["dropped"]
        dropped_by_conv[cid] = dropped
        words_all = words_kept = 0
        per = {}
        for r in prim.iter_rows(named=True):
            n, f = core.count_own_and_fillers(r["utterance"])
            words_all += n
            if r["turn_id"] in dropped:
                continue
            words_kept += n
            a = per.setdefault(r["speaker"], [0, 0, 0])
            a[0] += n
            a[1] += f
        for r in g.filter(~pl.col("is_primary")).iter_rows(named=True):
            if r["turn_id"] in dropped:
                continue
            nb = sum(w for w, t in zip(r["n_words"], r["utterance_type"]) if t == "backchannel")
            per.setdefault(r["speaker"], [0, 0, 0])[2] += nb
        conv_rows.append(dict(cid=cid, applies=dec["applies"], ann_any=dec["ann_start"] or dec["ann_end"],
                              words_all=words_all, words_kept=words_kept, n_main=len(turns),
                              has_bc=any(t == "backchannel" for ts_ in g["utterance_type"].to_list() for t in ts_)))
        for spk, (n, f, b) in per.items():
            pc_rows.append(dict(cid=cid, uid=spk, own=n, fill=f, bc=b, date=dates.get((cid, spk))))
    return pl.DataFrame(pc_rows), pl.DataFrame(conv_rows), dropped_by_conv


def c2_timestamps(tt, surv):
    """Word-level timestamp availability and channel->speaker mapping from the raw recognizer JSON."""
    prim = tt.filter(pl.col("is_primary")).select("conversation_id", "speaker", "t0", "t1")
    spans = {k[0]: g.sort("t0") for k, g in prim.group_by("conversation_id")}
    ok_time = ok_map = n = 0
    z = study_paths.open_candor_raw(ROOT)
    seen = set()
    for name in z.namelist():
        if not name.endswith(".json"):
            continue
        cid = name.split("--")[0].split("/")[-1]
        if cid not in spans:
            continue
        seen.add(cid)
        n += 1
        items = json.loads(z.read(name))["results"]["items"]
        words = [i for i in items if i["type"] == "pronunciation"]
        has = sum(1 for i in words if i.get("start_time") and i.get("end_time"))
        t_ok = bool(words) and has / len(words) >= 0.99
        ok_time += t_ok
        if not t_ok:
            continue
        sp = spans[cid]
        st, en, spk = sp["t0"].to_numpy(), sp["t1"].to_numpy(), sp["speaker"].to_list()
        votes: dict = {}
        for i in words:
            if not (i.get("start_time") and i.get("end_time")):
                continue
            mid = (float(i["start_time"]) + float(i["end_time"])) / 2
            j = int(np.searchsorted(st, mid, side="right")) - 1
            if j >= 0 and mid <= en[j]:
                votes.setdefault(i["channel_label"], {}).setdefault(spk[j], 0)
                votes[i["channel_label"]][spk[j]] += 1
        good, chosen = True, []
        if len(votes) != 2:
            good = False
        else:
            for ch, v in votes.items():
                tot = sum(v.values())
                top = max(v, key=v.get)
                chosen.append(top)
                if tot < 50 or v[top] / tot < 0.8:
                    good = False
        ok_map += bool(good and len(set(chosen)) == 2)
    return n, ok_time, ok_map


def main():
    t0 = time.time()
    DER.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(exist_ok=True)
    surv, rev, tt = load()
    pk, ck = ingest_keys(surv)
    pc, cv, dropped = process(surv, rev, tt, pk, ck)
    n_conv = cv.height

    # ---- C3
    applies = cv["applies"].mean()
    removed = int((cv["words_all"] - cv["words_kept"]).sum())
    rem_per = (cv["words_all"] - cv["words_kept"])
    trimming_rows = [
        ("conversations", n_conv, "", ""),
        ("share_rule_applies", round(applies, 4), ">=0.90", "PASS" if applies >= 0.90 else "FAIL"),
        ("share_with_usable_annotation_either_side", round(cv["ann_any"].mean(), 4), "", ""),
        ("share_with_at_least_one_word_removed", round((rem_per > 0).mean(), 4), "", ""),
        ("words_removed_total", removed, "", ""),
        ("words_removed_share_of_all_main_turn_words", round(removed / cv["words_all"].sum(), 5), "", ""),
        ("words_removed_per_conversation_median", float(rem_per.median()), "", ""),
        ("words_removed_per_conversation_p90", float(rem_per.quantile(0.9)), "", ""),
    ]
    write_csv(OUT / "trimming_check.csv", ["metric", "value", "threshold", "result"], trimming_rows)

    # ---- eligibility, C1
    pc = pc.with_columns(
        pl.col("uid").replace_strict(pk, default=None).alias("person_key"),
        pl.col("cid").replace_strict(ck, default=None).alias("conv_key"),
        (pl.col("own") >= core.MIN_OWN_WORDS).alias("elig"),
        pl.col("date").str.to_date().alias("d"),
    )
    pc.drop("uid", "cid", "date").write_parquet(DER / "person_conversation.parquet")
    el = pc.filter(pl.col("elig"))
    nconv = el.group_by("person_key").agg(pl.len().alias("n"), pl.col("d").min().alias("d0"), pl.col("d").max().alias("d1"))
    nconv = nconv.with_columns((pl.col("d1") - pl.col("d0")).dt.total_days().alias("span"))
    c1 = {k: int((nconv["n"] >= k).sum()) for k in (4, 5, 6, 7)}
    elig_people = nconv.filter(pl.col("n") >= core.MIN_CONVS)
    sp = elig_people["span"]
    flow = [
        ("conversations_in_release", n_conv, "", ""),
        ("person_conversation_rows", pc.height, "", ""),
        ("persons_in_release", pc["person_key"].n_unique(), "", ""),
        ("person_conversations_with_>=900_own_words_after_trimming", el.height, "", ""),
        ("persons_with_>=1_eligible_conversation", nconv.height, "", ""),
    ]
    for k in (4, 5, 6, 7):
        flow.append((f"persons_with_>={k}_eligible_conversations", c1[k], ">=100" if k == 5 else "", ("PASS" if c1[k] >= 100 else "FAIL") if k == 5 else ""))
    for lab, v in (("min", sp.min()), ("p25", sp.quantile(0.25)), ("median", sp.median()), ("p75", sp.quantile(0.75)), ("max", sp.max())):
        flow.append((f"date_span_days_among_5plus_persons_{lab}", float(v), "", ""))
    for k in (5,):
        flow.append((f"persons_{k}plus_with_span_ge_30_days", int((sp >= 30).sum()), "", ""))
    cohort = core.draw_cohort(elig_people["person_key"].to_list())
    flow += [("pilot_cohort_size", len(cohort), "50", "PASS" if len(cohort) == 50 else "FAIL"), ("pilot_cohort_seed", core.COHORT_SEED, "", "")]
    write_csv(OUT / "cohort_flow.csv", ["metric", "value", "threshold", "result"], flow)

    # set-aside list (key-map side)
    inv_pk = {v: k for k, v in pk.items()}
    core.write_private(str(PRIV / "candor_pilot_set_aside.csv"),
                       "person_key,corpus_user_id\n" + "".join(f"{k},{inv_pk[k]}\n" for k in cohort))

    # cohort sessions (keys + day offsets + numbers)
    cs = pc.filter(pl.col("person_key").is_in(cohort) & pl.col("elig")).sort("person_key", "d")
    cs = cs.with_columns((pl.col("d") - pl.col("d").min().over("person_key")).dt.total_days().alias("day_offset"))
    write_csv(OUT / "pilot_sessions.csv", ["person_key", "conv_key", "day_offset", "own_words", "fillers", "backchannel_words"],
              [(r["person_key"], r["conv_key"], r["day_offset"], r["own"], r["fill"], r["bc"]) for r in cs.iter_rows(named=True)])

    # ---- C2
    elig_pc = pc.filter(pl.col("elig"))
    rates = [core.filler_rate(r["fill"], r["own"]) for r in elig_pc.iter_rows(named=True)]
    med_fill = float(np.median(rates))
    inv_ck = {v: k for k, v in ck.items()}
    two = surv.group_by("conversation_id").agg(pl.col("user_id").unique().sort().alias("u"))
    uset = {r["conversation_id"]: r["u"] for r in two.iter_rows(named=True)}
    prim = tt.filter(pl.col("is_primary"))
    sl_ok = 0
    for cid, g in prim.group_by("conversation_id"):
        s = g["speaker"]
        spk = sorted(s.drop_nulls().unique().to_list())
        sl_ok += int(s.null_count() == 0 and len(spk) == 2 and spk == uset.get(cid[0]))
    n_raw, ok_time, ok_map = c2_timestamps(tt, surv)
    ok_both = ok_map  # mapping implies word times (mapping is only attempted when times pass)
    nt_prim = int((cv["n_main"] > 0).sum())
    bc_share = float(cv["has_bc"].mean())
    fit = [
        ("speaker_label_per_turn_share_of_conversations", round(sl_ok / n_conv, 4), ">=0.95", "PASS" if sl_ok / n_conv >= 0.95 else "FAIL"),
        ("word_timestamps_in_naturalturn_table_share", 0.0, "", "reported only; the table has per-turn times"),
        ("raw_json_conversations_checked", n_raw, "", ""),
        ("raw_json_word_times_share", round(ok_time / n_conv, 4), "", ""),
        ("word_timestamps_with_channel_speaker_mapping_share", round(ok_both / n_conv, 4), ">=0.95", "PASS" if ok_both / n_conv >= 0.95 else "FAIL"),
        ("median_filler_rate_per_1000_own_words", round(med_fill, 3), ">=10", "PASS" if med_fill >= 10 else "FAIL"),
        ("filler_rate_basis_speaker_conversations", elig_pc.height, "", ""),
        ("naturalturn_conversations_with_main_turns_share", round(nt_prim / n_conv, 4), "1.0", "PASS" if nt_prim == n_conv else "FAIL"),
        ("naturalturn_conversations_with_backchannel_share", round(bc_share, 4), ">=0.95", "PASS" if bc_share >= 0.95 else "FAIL"),
    ]
    write_csv(OUT / "transcript_fitness.csv", ["metric", "value", "threshold", "result"], fit)

    # ---- redaction of cohort main turns and backchannel rows (unredacted text never written)
    import spacy
    nlp = spacy.load("en_core_web_sm", disable=["parser", "lemmatizer", "tagger", "attribute_ruler"])
    ck_el = set(cs["conv_key"].to_list())
    pk_of = {(r["person_key"], r["conv_key"]): r["d"] for r in cs.iter_rows(named=True)}
    first = {r["person_key"]: r["d"] for r in pc.filter(pl.col("person_key").is_in(cohort) & pl.col("elig")).group_by("person_key").agg(pl.col("d").min()).iter_rows(named=True)}
    rows = []
    for r in tt.iter_rows(named=True):
        pkey = pk.get(r["speaker"])
        if pkey not in first:
            continue
        ckey = ck[r["conversation_id"]]
        if ckey not in ck_el or (pkey, ckey) not in pk_of or r["turn_id"] in dropped[r["conversation_id"]]:
            continue
        rows.append(dict(person_key=pkey, conv_key=ckey, day_offset=(pk_of[(pkey, ckey)] - first[pkey]).days,
                         turn_id=r["turn_id"], is_primary=r["is_primary"], start=r["t0"], stop=r["t1"], text=core.clean(r["utterance"])))
    docs = nlp.pipe([x["text"] for x in rows], batch_size=64)
    totals: dict = {}
    for x, doc in zip(rows, docs):
        x["text"], c = core.redact(x["text"], doc=doc)
        for k, v in c.items():
            totals[k] = totals.get(k, 0) + v
    pl.DataFrame(rows).write_parquet(DER / "cohort_redacted.parquet")
    (DER / "redaction_counts.json").write_text(json.dumps(totals, sort_keys=True))
    (OUT / "run_manifest_step2.json").write_text(json.dumps(dict(
        revision=REV, cohort_seed=core.COHORT_SEED, cohort_size=len(cohort), rows_redacted=len(rows),
        redaction_counts=totals, runtime_s=round(time.time() - t0), spacy_model="en_core_web_sm",
        rules="see the docstring of core.py"), indent=1, sort_keys=True))
    print("done", round(time.time() - t0), "s", c1, med_fill, applies, totals)


if __name__ == "__main__":
    main()
