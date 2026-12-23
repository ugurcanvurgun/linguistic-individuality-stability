"""Generate the fully synthetic sample data in sample_data/ (fixed seed; the committed files are the output of this script).

Everything is invented from a small built-in vocabulary of common English words and fillers. No text, identifier, name or value of any real corpus is
used. The files have exactly the formats the pipeline reads (docs/DATA_SCHEMA.md):
  sample_data/candor/surveys/survey.parquet
  sample_data/candor/annotations/qualitative_review/review.csv
  sample_data/candor/transcripts/transcript_natural_turn.parquet
  sample_data/candor/transcripts/synthetic_raw/synthetic_raw_recognizer.zip      (word-level recognizer output, one JSON per call)
  sample_data/sporc/metadata/{episode_catalog,episode_metrics,host_episode_index,podcast_catalog}.parquet
  sample_data/sporc/turns/<podcast_id>.parquet                                      (turn text of each show)
Usage   .venv/bin/python scripts/make_sample_data.py [--out sample_data] [--seed 20260101]

Design of the invented speakers. Each speaker has fixed habits (how often they say I versus we or you, how many fillers, assent words, negations,
adverbs, how rare their nouns are, their speaking rate). In a call the habits show more and more as the minutes pass (the first minutes are closer to
the population average and to the partner), and each call has its own topic words. So the pipeline finds a person part, a partner part, a
conversation part and a build-up over minutes, like the study's questions, but the numbers say nothing about the real data.
"""
from __future__ import annotations
import argparse
import datetime as dt
import json
import zipfile
from pathlib import Path
import numpy as np
import polars as pl

SEED = 20260101
N_SPEAKERS = 36              # CANDOR-style speakers
N_ROUNDS = 6                 # up to six calls per speaker, each with a different partner; some pairs drop out, so speakers have 3 to 6 calls
DROP_PAIR = 0.15             # chance that a pair does not call in a round
TARGET_WORDS = 1150          # own words per speaker and call (the pipeline needs at least 900 after trimming)
HOSTS_PER_CATEGORY = 12      # SPoRC-style hosts per category; 10 solo-type and 10 guest-type, 8 of them both
CATEGORIES = ["category_a", "category_b"]
WEEKS_PER_TYPE = 3

PRON_I, PRON_WE, PRON_YOU, PRON_OTHER = ["I"], ["we"], ["you"], ["he", "she", "they", "it"]
NOUNS = ("time day thing way place house room car street town city school work job friend family father mother brother sister child kid dog cat "
         "garden kitchen table window door book story game film song music water food coffee dinner lunch weather season summer winter money "
         "problem question idea reason plan trip walk party team boss office market store picture phone computer machine bridge river mountain "
         "forest island harbour orchard bakery library station ticket sandwich blanket ladder lantern puzzle compass").split()
RARE_NOUNS = "harbour orchard bakery library station ticket blanket ladder lantern puzzle compass bridge island mountain forest machine".split()
VERBS = [("go", "went", "goes"), ("see", "saw", "sees"), ("make", "made", "makes"), ("take", "took", "takes"), ("get", "got", "gets"),
         ("know", "knew", "knows"), ("think", "thought", "thinks"), ("want", "wanted", "wants"), ("use", "used", "uses"),
         ("find", "found", "finds"), ("give", "gave", "gives"), ("tell", "told", "tells"), ("work", "worked", "works"),
         ("call", "called", "calls"), ("try", "tried", "tries"), ("ask", "asked", "asks"), ("need", "needed", "needs"),
         ("feel", "felt", "feels"), ("leave", "left", "leaves"), ("keep", "kept", "keeps"), ("start", "started", "starts"),
         ("watch", "watched", "watches"), ("play", "played", "plays"), ("cook", "cooked", "cooks"), ("build", "built", "builds"),
         ("read", "read", "reads"), ("walk", "walked", "walks"), ("buy", "bought", "buys"), ("meet", "met", "meets"), ("like", "liked", "likes")]
ADJS = "good big small old new long short little great nice quiet busy warm cold early late easy hard simple strange lovely fresh".split()
ADVERBS = "really actually probably usually always sometimes often just quite maybe basically honestly mostly pretty generally".split()
PREPS = "in on at with from to for about after before near behind under over around".split()
DETS = "the a the a this that my our your".split()
AUX_PRES = ["do", "can", "will", "should", "could", "would"]
CONJ = "and but so because or if when while".split()
ASSENT = ["yeah", "okay", "yes", "yeah", "okay", "yep"]
BACKCHANNELS = ["yeah", "mm hmm", "uh huh", "okay", "right"]
POP = dict(p_i=0.30, p_we=0.15, p_you=0.18, p_neg=0.12, p_adv=0.20, p_fill=0.035, p_um=0.5, p_assent=0.10, rarity=0.35, rate=2.5, p_past=0.40)
TRAIT_SD = dict(p_i=0.12, p_we=0.07, p_you=0.08, p_neg=0.06, p_adv=0.10, p_fill=0.020, p_um=0.25, p_assent=0.08, rarity=0.25, rate=0.35, p_past=0.20)
BOUNDS = dict(p_i=(0.02, 0.8), p_we=(0.0, 0.5), p_you=(0.0, 0.5), p_neg=(0.0, 0.5), p_adv=(0.0, 0.7), p_fill=(0.002, 0.12), p_um=(0.05, 0.95),
              p_assent=(0.0, 0.4), rarity=(0.0, 1.0), rate=(1.8, 3.4), p_past=(0.05, 0.9))


def make_trait(rng):
    return {k: float(np.clip(POP[k] + rng.normal(0, TRAIT_SD[k]), *BOUNDS[k])) for k in POP}


def mix(own, other, minute, rng_call):
    """Habits shown at `minute`: population average at the start, the speaker's own habits later, a pull towards the partner early on."""
    w = 1.0 - np.exp(-minute / 3.5)
    return {k: POP[k] + (own[k] - POP[k]) * w + 0.35 * (other[k] - POP[k]) * (1 - w) + rng_call.get(k, 0.0) for k in POP}


def pick_noun(rng, rarity, topic):
    if topic and rng.random() < 0.30:
        return topic[rng.integers(len(topic))]
    if rng.random() < rarity:
        return RARE_NOUNS[rng.integers(len(RARE_NOUNS))]
    common = NOUNS[:45]
    return common[rng.integers(len(common))]


def clause(rng, h, topic, first):
    r = rng.random()
    if r < h["p_i"]:
        subj, plural = "I", True
    elif r < h["p_i"] + h["p_we"]:
        subj, plural = "we", True
    elif r < h["p_i"] + h["p_we"] + h["p_you"]:
        subj, plural = "you", True
    elif rng.random() < 0.5:
        subj, plural = PRON_OTHER[rng.integers(len(PRON_OTHER))], False
        plural = subj == "they"
    else:
        subj, plural = f"{DETS[rng.integers(len(DETS))]} {pick_noun(rng, h['rarity'], topic)}", False
    verb = VERBS[rng.integers(len(VERBS))]
    neg = rng.random() < h["p_neg"]
    adv = ADVERBS[rng.integers(len(ADVERBS))] if rng.random() < h["p_adv"] else None
    words = [subj]
    if rng.random() < h["p_past"]:
        if neg:
            words += ["didn't", verb[0]]
        else:
            words += ([adv] if adv else []) + [verb[1]]
            adv = None
    elif rng.random() < 0.45:
        aux = AUX_PRES[rng.integers(len(AUX_PRES))]
        words += [aux + ("n't" if neg and aux in ("do", "can", "should", "could", "would") else "")]
        if neg and aux == "will":
            words[-1] = "won't"
        elif neg and not words[-1].endswith("n't") and not words[-1] == "won't":
            words += ["not"]
        words += ([adv] if adv else []) + [verb[0]]
        adv = None
    else:
        third = subj in ("he", "she", "it") or (subj.split()[0] in DETS and not plural)
        if neg:
            words += ["doesn't" if third else "don't", verb[0]]
        else:
            words += ([adv] if adv else []) + [verb[2] if third else verb[0]]
        adv = None
    if rng.random() < 0.8:
        det = DETS[rng.integers(len(DETS))]
        adj = [ADJS[rng.integers(len(ADJS))]] if rng.random() < 0.35 else []
        words += [det] + adj + [pick_noun(rng, h["rarity"], topic)]
    if rng.random() < 0.40:
        words += [PREPS[rng.integers(len(PREPS))], DETS[rng.integers(len(DETS))], pick_noun(rng, h["rarity"], topic)]
    if adv and rng.random() < 0.7:
        words += [adv]
    return words


def sentence(rng, h, topic):
    words = []
    if rng.random() < h["p_assent"]:
        words += [ASSENT[rng.integers(len(ASSENT))]]
        if rng.random() < 0.4:
            words[-1] += ","
    for c in range(1 + int(rng.random() < 0.55) + int(rng.random() < 0.15)):
        if c:
            words += [CONJ[rng.integers(len(CONJ))]]
        cl = clause(rng, h, topic, c == 0)
        out = []
        for w in cl:
            out.append(w)
            if rng.random() < h["p_fill"]:
                out.append("um" if rng.random() < h["p_um"] else "uh")
        words += out
    s = " ".join(words)
    s = s[0].upper() + s[1:] if not s.startswith("I ") else s
    return s + ("?" if rng.random() < 0.08 else ".")


def speak(rng, own, other, call_shift, topic, minute0, rate_wps, n_words):
    """One turn of about n_words words starting at minute0. Returns (sentences, durations in seconds)."""
    sents, durs, t, w = [], [], minute0 * 60.0, 0
    while w < n_words:
        h = mix(own, other, t / 60.0, call_shift)
        s = sentence(rng, h, topic)
        n = len(s.split())
        d = n / max(0.8, rate_wps) + float(rng.uniform(0.15, 0.5))
        sents.append(s); durs.append(d); t += d; w += n
    return sents, durs


# ------------------------------------------------------------------------------------------------------------------------------- CANDOR style
def make_candor(rng, out: Path):
    ids = [f"user_{i + 1:03d}" for i in range(N_SPEAKERS)]
    traits = {u: make_trait(rng) for u in ids}
    base = dt.date(2020, 1, 6)
    pairs_used = set()
    calls = []
    for rnd in range(N_ROUNDS):
        for _ in range(200):
            perm = [int(x) for x in rng.permutation(N_SPEAKERS)]
            pairs = [(perm[i], perm[i + 1]) for i in range(0, N_SPEAKERS, 2)]
            if all(frozenset(p) not in pairs_used for p in pairs):
                break
        for a, b in pairs:
            pairs_used.add(frozenset((a, b)))
            if rng.random() >= DROP_PAIR:
                calls.append((rnd, ids[a], ids[b]))
    n_calls = {u: sum(u in c[1:] for c in calls) for u in ids}
    assert min(n_calls.values()) >= 3, "every speaker needs at least three calls; change the seed or DROP_PAIR"
    surv, review, tt_rows, raw = [], [], [], {}
    for n, (rnd, ua, ub) in enumerate(calls):
        cid = f"conv_{n + 1:04d}"
        topic = [NOUNS[int(i)] for i in rng.choice(len(NOUNS), 8, replace=False)]
        shift = {u: {k: float(rng.normal(0, TRAIT_SD[k] * 0.35)) for k in POP} for u in (ua, ub)}
        for u in (ua, ub):
            d = base + dt.timedelta(days=int(rnd * 21 + rng.integers(0, 14)))
            surv.append(dict(conversation_id=cid, user_id=u, date=d.isoformat()))
        chans = {ua: "ch_0", ub: "ch_1"} if rng.random() < 0.5 else {ua: "ch_1", ub: "ch_0"}
        spk, t, tid = ub if rng.random() < 0.5 else ua, 4.0, 0
        words_own = {ua: 0, ub: 0}
        rows, rawwords = [], []
        # greeting turn (the pipeline drops the first transcript turn)
        order = []
        while True:
            if tid == 0:
                nw = 12
            else:
                nw = int(np.clip(rng.lognormal(3.1, 0.55), 6, 90))
            other = ua if spk == ub else ub
            sents, durs = speak(rng, traits[spk], traits[other], shift[spk], topic, (t - 4.0) / 60.0, traits[spk]["rate"], nw)
            starts, stops, tt = [], [], t
            for s, d in zip(sents, durs):
                starts.append(round(tt, 2)); stops.append(round(tt + d - 0.1, 2)); tt += d
            rows.append(dict(conversation_id=cid, turn_id=tid, is_primary=True, speaker=spk, start=starts, stop=stops, utterance=" ".join(sents),
                             utterance_type=["statement"] * len(sents), n_words=[len(s.split()) for s in sents]))
            for s, a, b in zip(sents, starts, stops):
                ws = s.replace("?", "").replace(".", "").replace(",", "").split()
                for j, w in enumerate(ws):
                    rawwords.append((a + (b - a) * j / len(ws), a + (b - a) * (j + 0.9) / len(ws), w, chans[spk]))
            if tid > 0:
                words_own[spk] += sum(len(s.split()) for s in sents)
            tid += 1
            t = tt + float(rng.uniform(0.2, 0.9))
            if rng.random() < 0.45:      # a short backchannel from the listener
                bc = BACKCHANNELS[rng.integers(len(BACKCHANNELS))]
                bs = round(t - 0.8, 2)
                rows.append(dict(conversation_id=cid, turn_id=tid, is_primary=False, speaker=other, start=[bs], stop=[round(bs + 0.5, 2)], utterance=bc,
                                 utterance_type=["backchannel"], n_words=[len(bc.split())]))
                for j, w in enumerate(bc.split()):
                    rawwords.append((bs + 0.25 * j, bs + 0.25 * j + 0.22, w, chans[other]))
                tid += 1
            if min(words_own.values()) >= TARGET_WORDS:
                break
            spk = other
        last_stop = max(r["stop"][-1] for r in rows if r["is_primary"])
        first_start = rows[0]["start"][0]
        second = [r for r in rows if r["is_primary"]][1]["start"][0]
        if rng.random() < 0.75:
            review.append(dict(conversation_id=cid, true_start_sec=round(second - 0.5, 2), true_end_sec=round(last_stop + 2.0, 2)))
        else:
            review.append(dict(conversation_id=cid, true_start_sec=None, true_end_sec=None))
        tt_rows += rows
        items = [dict(type="pronunciation", start_time=f"{a:.2f}", end_time=f"{b:.2f}", channel_label=c, alternatives=[dict(content=w)])
                 for a, b, w, c in sorted(rawwords)]
        raw[cid] = json.dumps(dict(results=dict(items=items)), separators=(",", ":"))
    (out / "candor/surveys").mkdir(parents=True, exist_ok=True)
    (out / "candor/annotations/qualitative_review").mkdir(parents=True, exist_ok=True)
    (out / "candor/transcripts/synthetic_raw").mkdir(parents=True, exist_ok=True)
    pl.DataFrame(surv).write_parquet(out / "candor/surveys/survey.parquet")
    pl.DataFrame(review, schema=dict(conversation_id=pl.String, true_start_sec=pl.Float64, true_end_sec=pl.Float64)).write_csv(
        out / "candor/annotations/qualitative_review/review.csv")
    schema = dict(conversation_id=pl.String, turn_id=pl.Int64, is_primary=pl.Boolean, speaker=pl.String, start=pl.List(pl.Float64), stop=pl.List(pl.Float64),
                  utterance=pl.String, utterance_type=pl.List(pl.String), n_words=pl.List(pl.Int64))
    pl.DataFrame(tt_rows, schema=schema).write_parquet(out / "candor/transcripts/transcript_natural_turn.parquet")
    zp = out / "candor/transcripts/synthetic_raw/synthetic_raw_recognizer.zip"
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
        for cid in sorted(raw):
            zi = zipfile.ZipInfo(f"{cid}--synthetic.json", date_time=(2026, 1, 1, 0, 0, 0))
            zi.compress_type = zipfile.ZIP_DEFLATED
            z.writestr(zi, raw[cid])
    return len(calls), len(tt_rows)


# ------------------------------------------------------------------------------------------------------------------------------- SPoRC style
def make_sporc(rng, out: Path):
    start = dt.date(2020, 5, 1)
    (out / "sporc/metadata").mkdir(parents=True, exist_ok=True)
    (out / "sporc/turns").mkdir(parents=True, exist_ok=True)
    cat_rows, ep_rows, met_rows, he_rows, pod_rows = [], [], [], [], []
    n_ep = 0
    for ci, cat in enumerate(CATEGORIES):
        for hi in range(HOSTS_PER_CATEGORY):
            pid = f"show_{ci * HOSTS_PER_CATEGORY + hi + 1:03d}"
            host = f"host_{ci * HOSTS_PER_CATEGORY + hi + 1:03d}"
            pod_rows.append(dict(podcast_id=pid, primary_category=cat))
            trait = make_trait(rng)
            guest_trait = make_trait(rng)
            types = (["solo"] if hi < 10 else []) + (["guest"] if hi >= 2 else [])
            turns = []
            for typ in types:
                weeks = sorted(int(w) for w in rng.choice(8, WEEKS_PER_TYPE, replace=False))
                for wk in weeks:
                    n_ep += 1
                    eid = f"ep_{n_ep:04d}"
                    day = int(wk * 7 + rng.integers(0, 7))
                    d = start + dt.timedelta(days=day)
                    topic = [NOUNS[int(i)] for i in rng.choice(len(NOUNS), 8, replace=False)]
                    shift = {k: float(rng.normal(0, TRAIT_SD[k] * 0.35)) for k in POP}
                    host_words = guest_words = 0
                    t, tc, rows = float(rng.integers(0, 40)), 0, []
                    target_host = int(rng.integers(1200, 1500))
                    while host_words < target_host or (typ == "guest" and guest_words < 450):
                        if typ == "solo":
                            nw = int(np.clip(rng.lognormal(4.3, 0.5), 40, 300))
                            who, nm, own, oth = host, host, trait, trait
                        else:
                            guest_turn = tc % 2 == 1
                            nw = int(np.clip(rng.lognormal(3.6 if not guest_turn else 3.3, 0.6), 8, 150))
                            who = "guest_" + eid[3:] if guest_turn else host
                            own, oth = (guest_trait, trait) if guest_turn else (trait, guest_trait)
                        sents, durs = speak(rng, own, oth, shift, topic, (t - rows[0]["start_time"]) / 60.0 if rows else 0.0, own["rate"], nw)
                        text = " ".join(sents)
                        rows.append(dict(episode_id=eid, turn_text=text, turn_count=tc, start_time=round(t, 2), end_time=round(t + sum(durs), 2),
                                         inferred_speaker_name=who))
                        n = len(text.split())
                        if who == host:
                            host_words += n
                        else:
                            guest_words += n
                        t += sum(durs) + float(rng.uniform(0.3, 1.0))
                        tc += 1
                    turns += rows
                    ep_rows.append(dict(episode_id=eid, podcast_id=pid, num_main_speakers=1 if typ == "solo" else 2,
                                        episode_date=int(dt.datetime(d.year, d.month, d.day, 12, tzinfo=dt.timezone.utc).timestamp() * 1000),
                                        language="en", ep_title=f"synthetic episode {n_ep:04d}", mp3_url=f"https://example.invalid/audio/{eid}.mp3",
                                        duration_seconds=float(round(t - rows[0]["start_time"], 1)), **{f"category{i}": (cat if i == 1 else None) for i in range(1, 11)}))
                    met_rows.append(dict(episode_id=eid, host_word_count=host_words, guest_word_count=guest_words))
                    he_rows.append(dict(episode_id=eid, name_normalized=host))
            pl.DataFrame(turns).write_parquet(out / f"sporc/turns/{pid}.parquet")
    pl.DataFrame(ep_rows).write_parquet(out / "sporc/metadata/episode_catalog.parquet")
    pl.DataFrame(met_rows).write_parquet(out / "sporc/metadata/episode_metrics.parquet")
    pl.DataFrame(he_rows).write_parquet(out / "sporc/metadata/host_episode_index.parquet")
    pl.DataFrame(pod_rows).write_parquet(out / "sporc/metadata/podcast_catalog.parquet")
    return n_ep


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "sample_data"))
    ap.add_argument("--seed", type=int, default=SEED)
    a = ap.parse_args(argv)
    out = Path(a.out)
    calls, rows = make_candor(np.random.default_rng([a.seed, 1]), out)
    eps = make_sporc(np.random.default_rng([a.seed, 2]), out)
    print(f"sample data written to {out}: {N_SPEAKERS} CANDOR-style speakers, {calls} calls, {rows} turn rows; {len(CATEGORIES) * HOSTS_PER_CATEGORY} SPoRC-style hosts, {eps} episodes")


if __name__ == "__main__":
    main()
