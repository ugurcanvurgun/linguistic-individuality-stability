"""Feature extraction for Study 1 (SPoRC pilot, P3): redaction, tokenization, 17 features on 500-word windows.

FIXED RULES (frozen before any pilot data was computed; do not change after seeing data)
Text rules
  * Unicode NFKC, curly quotes to ASCII, whitespace collapsed. One tokenizer: spaCy en_core_web_sm 3.8.0.
  * A word token has at least one letter or digit and is not a clitic piece (n't, 's, 'm, 're, 've, 'll, 'd).
    Clitic pieces are attached to the preceding word and are not counted. Numbers are words. Punctuation is not.
  * Types are lowercase word strings.
Redaction (before any feature): emails, URLs, phones by regex, then spaCy NER on the result for
  PERSON GPE LOC ORG FAC. Each span becomes ONE placeholder token ([EMAIL] [URL] [PHONE] [PERSON] [GPE]
  [LOC] [ORG] [FAC]). Placeholders count as words for window length (token counts stay exact) but are
  excluded from "eligible words": every denominator, MATTR, MTLD, word frequency, dependency arcs.
  Fillers (um, uh) stay in the text and DO enter eligible-word denominators.
Windows: the host's own word tokens of one episode in turn order; contiguous, non-overlapping, 500 words;
  the trailing remainder is dropped. Episodes are never joined.
Turn features: a turn belongs to the window that contains its first word token (turns are SPoRC speaker turns).
Validity: token-based features need at least MIN_ELIGIBLE eligible words in the window; MATTR and MTLD need at
  least 50; any zero denominator makes the value invalid with a reason. No imputation.
Features (id: definition)
  pronoun_rate: non-possessive personal pronouns / eligible words (frozen lexicon, "her" decided by the PRP$ tag)
  fps_share: (i, me, my, mine) / all personal and possessive pronoun forms in the lexicon
  article_rate: a, an, the / eligible; preposition_rate: ADP / eligible; conjunction_rate: CCONJ+SCONJ / eligible
  noun_rate NOUN, verb_rate VERB (AUX excluded), adjective_rate ADJ, adverb_rate ADV, each / eligible
  dep_length: per sentence, mean |dependent - head| distance in spaCy token positions (arcs with both ends
     words, none a placeholder, root and punct arcs excluded); mean over sentences with at least one arc
  mattr50: moving-average TTR, window 50, over the eligible lowercase sequence
  mtld: McCarthy and Jarvis, TTR threshold .72, mean of forward and reverse, partial factor
  log_word_freq: mean wordfreq Zipf over content words (NOUN VERB ADJ ADV, alphabetic, eligible); words
     unknown to wordfreq (Zipf 0) are excluded and counted out of the denominator
  mean_turn_length: eligible words per turn; question_rate: turns whose text ends in '?' / turns
  filler_rate (reported, not one of the 15): 1000 * (um+uh+umm+uhh) / eligible
  speech_rate (reported, not one of the 15): eligible words per speaking minute over turns with valid timing
Windows schema (long): corpus, person_id, session_id, window_id, start_token, end_token, token_count,
  feature_id, value, numerator, denominator, valid, invalid_reason.
"""
from __future__ import annotations

import csv
import datetime as dt
import hashlib
import json
import math
import os
import re
import sys
import time
import unicodedata
from dataclasses import dataclass
from pathlib import Path

WINDOW = 500
MIN_ELIGIBLE = 250
MIN_LEX = 50
MTLD_THRESHOLD = 0.72

PH_TYPES = ["EMAIL", "URL", "PHONE", "PERSON", "GPE", "LOC", "ORG", "FAC"]
NER_TYPES = {"PERSON", "GPE", "LOC", "ORG", "FAC"}
SENTINEL = {t: f"xx{t.lower()}xx" for t in PH_TYPES}          # single alphabetic tokens fed to the parser
SENT2TYPE = {v: k for k, v in SENTINEL.items()}
PLACEHOLDER = {t: f"[{t}]" for t in PH_TYPES}                 # the fixed placeholder per entity type

COUNTED = ["pronoun_rate", "fps_share", "article_rate", "preposition_rate", "conjunction_rate",
           "noun_rate", "verb_rate", "adjective_rate", "adverb_rate", "dep_length", "mattr50", "mtld",
           "log_word_freq", "mean_turn_length", "question_rate"]
EXTRA = ["filler_rate", "speech_rate"]
FEATURES = COUNTED + EXTRA

PERSONAL = {"i", "me", "we", "us", "you", "he", "him", "she", "they", "them", "it",
            "myself", "yourself", "himself", "herself", "itself", "ourselves", "yourselves", "themselves"}
POSSESSIVE = {"my", "mine", "your", "yours", "his", "its", "our", "ours", "their", "theirs", "hers"}
FPS = {"i", "me", "my", "mine"}
ARTICLES = {"a", "an", "the"}
FILLERS = {"um", "uh", "umm", "uhh"}
CLITICS = {"n't", "'s", "'m", "'re", "'ve", "'ll", "'d"}
CONTENT_POS = {"NOUN", "VERB", "ADJ", "ADV"}


# ----------------------------------------------------------------------------- text, redaction
def normalize(text: str) -> str:
    t = unicodedata.normalize("NFKC", text or "")
    t = t.replace("\u2019", "'").replace("\u2018", "'").replace("\u201c", '"').replace("\u201d", '"')
    return re.sub(r"\s+", " ", t).strip()


_EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
_URL = re.compile(r"(?:https?://|www\.)\S+|\b[a-z0-9-]+(?:\.[a-z0-9-]+)*\.(?:com|org|net|io|co|edu|gov|fm|tv|me|us|uk|ca|app|info)\b(?:/\S*)?", re.I)
_PHONE = re.compile(r"(?<![\w.])(?:\+?1[\s.-]?)?(?:\(\d{3}\)\s?|\d{3}[\s.-])\d{3}[\s.-]\d{4}(?!\w)|(?<![\w.])\d{10}(?!\w)")


def regex_redact(text: str):
    """Emails, URLs, phones to sentinels. Returns (text, [(type, original)]) in left-to-right order."""
    found = []
    for etype, rx in (("EMAIL", _EMAIL), ("URL", _URL), ("PHONE", _PHONE)):
        def sub(m, etype=etype):
            found.append((m.start(), etype, m.group(0)))
            return f" {SENTINEL[etype]} "
        text = rx.sub(sub, text)
    return re.sub(r"\s+", " ", text).strip(), [(t, o) for _, t, o in sorted(found)]


def ner_redact(text: str, doc):
    """Replace PERSON/GPE/LOC/ORG/FAC spans of an NER-annotated doc by sentinels. Returns (text, [(type, original)])."""
    spans = [e for e in doc.ents if e.label_ in NER_TYPES and e.text.strip().lower() not in SENT2TYPE]
    out, last, found = [], 0, []
    for e in spans:
        out.append(text[last:e.start_char])
        out.append(f" {SENTINEL[e.label_]} ")
        found.append((e.label_, e.text))
        last = e.end_char
    out.append(text[last:])
    return re.sub(r"\s+", " ", "".join(out)).strip(), found


# ----------------------------------------------------------------------------- token model
@dataclass
class Tok:
    text: str            # lowercase surface form (sentinel for placeholders)
    pos: str
    tag: str
    idx: int             # raw spaCy position inside its turn
    head: int            # raw head position inside its turn
    dep: str
    sent: int            # sentence id, unique inside the episode
    turn: int            # turn id inside the episode
    ph: str | None = None  # placeholder type or None

    @property
    def eligible(self) -> bool:
        return self.ph is None


@dataclass
class TurnInfo:
    turn: int
    first: int           # stream index of the turn's first word token
    n_eligible: int
    ends_q: bool
    ends_punct: bool
    start: float | None
    end: float | None


def mk(words, turn=0, sent=0, start_idx=0):
    """Test helper: [(text, pos[, tag[, head[, dep]]])] to Tok list. A text in SENT2TYPE becomes a placeholder."""
    out = []
    for i, w in enumerate(words):
        text, pos = w[0], w[1]
        tag = w[2] if len(w) > 2 else pos
        head = w[3] if len(w) > 3 and w[3] is not None else start_idx + i
        dep = w[4] if len(w) > 4 else "dep"
        out.append(Tok(text.lower(), pos, tag, start_idx + i, head, dep, sent, turn, SENT2TYPE.get(text.lower())))
    return out


def is_word(token) -> bool:
    t = token.text
    if token.is_space or token.is_punct or not any(c.isalnum() for c in t):
        return False
    return t.lower() not in CLITICS and not t.startswith("'")


def doc_to_toks(doc, turn: int, sent_base: int):
    toks, s = [], sent_base - 1
    sent_of = {}
    for t in doc:
        if t.is_sent_start or s < sent_base:
            s += 1
        sent_of[t.i] = s
    for t in doc:
        if not is_word(t):
            continue
        low = t.text.lower()
        toks.append(Tok(low, t.pos_, t.tag_, t.i, t.head.i, t.dep_, sent_of[t.i], turn, SENT2TYPE.get(low)))
    return toks, (max(sent_of.values()) + 1 if sent_of else sent_base)


def make_windows(n: int, size: int = WINDOW):
    """Contiguous non-overlapping windows; trailing remainder dropped."""
    return [(s, s + size) for s in range(0, n - size + 1, size)]


# ----------------------------------------------------------------------------- lexical diversity
def mattr(seq, w=50):
    if len(seq) < w:
        return None
    ttrs = [len(set(seq[i:i + w])) / w for i in range(len(seq) - w + 1)]
    return sum(ttrs) / len(ttrs)


def _mtld_dir(seq, thr):
    terms, count, factors, ttr = set(), 0, 0.0, 1.0
    for w in seq:
        count += 1
        terms.add(w)
        ttr = len(terms) / count
        if ttr <= thr:
            factors += 1
            terms, count = set(), 0
    if count > 0:
        factors += (1 - ttr) / (1 - thr)
    return None if factors == 0 else len(seq) / factors


def mtld(seq, thr=MTLD_THRESHOLD):
    if not seq:
        return None
    f, r = _mtld_dir(seq, thr), _mtld_dir(seq[::-1], thr)
    if f is None or r is None:
        return None
    return (f + r) / 2


def _zipf(word: str) -> float:
    from wordfreq import zipf_frequency
    return zipf_frequency(word, "en")


# ----------------------------------------------------------------------------- window features
def _row(value=None, num=None, den=None, reason=None):
    ok = reason is None and value is not None and not (isinstance(value, float) and math.isnan(value))
    return {"value": value if ok else None, "numerator": num, "denominator": den,
            "valid": bool(ok), "invalid_reason": None if ok else (reason or "undefined")}


def compute_window_features(toks, turns, min_eligible=MIN_ELIGIBLE, zipf=_zipf):
    """toks: word Tok list of one window (placeholders included); turns: TurnInfo list for turns starting inside it."""
    res = {}
    el = [t for t in toks if t.eligible]
    n = len(el)
    short = n < min_eligible

    def rate(fid, pred):
        if n == 0:
            res[fid] = _row(reason="zero_denominator"); return
        if short:
            res[fid] = _row(reason="too_few_eligible_words"); return
        k = sum(1 for t in el if pred(t))
        res[fid] = _row(k / n, k, n)

    rate("pronoun_rate", lambda t: (t.text in PERSONAL) or (t.text == "her" and t.tag != "PRP$"))
    # FPS share
    if short:
        res["fps_share"] = _row(reason="too_few_eligible_words" if n else "zero_denominator")
    else:
        pron = [t for t in el if t.text in PERSONAL or t.text in POSSESSIVE or t.text == "her"]
        if not pron:
            res["fps_share"] = _row(reason="zero_denominator")
        else:
            k = sum(1 for t in pron if t.text in FPS)
            res["fps_share"] = _row(k / len(pron), k, len(pron))
    rate("article_rate", lambda t: t.text in ARTICLES)
    rate("preposition_rate", lambda t: t.pos == "ADP")
    rate("conjunction_rate", lambda t: t.pos in ("CCONJ", "SCONJ"))
    rate("noun_rate", lambda t: t.pos == "NOUN")
    rate("verb_rate", lambda t: t.pos == "VERB")
    rate("adjective_rate", lambda t: t.pos == "ADJ")
    rate("adverb_rate", lambda t: t.pos == "ADV")
    # filler (extra)
    if n == 0:
        res["filler_rate"] = _row(reason="zero_denominator")
    elif short:
        res["filler_rate"] = _row(reason="too_few_eligible_words")
    else:
        k = sum(1 for t in el if t.text in FILLERS)
        res["filler_rate"] = _row(1000.0 * k / n, k, n)
    # dependency length
    if short:
        res["dep_length"] = _row(reason="too_few_eligible_words" if n else "zero_denominator")
    else:
        key = {(t.turn, t.idx): t for t in toks}
        per = {}
        for t in toks:
            if t.dep in ("ROOT", "punct") or t.ph is not None or t.head == t.idx:
                continue
            h = key.get((t.turn, t.head))
            if h is None or h.ph is not None:
                continue
            per.setdefault((t.turn, t.sent), []).append(abs(t.idx - t.head))
        if not per:
            res["dep_length"] = _row(reason="zero_denominator")
        else:
            sm = [sum(v) / len(v) for v in per.values()]
            res["dep_length"] = _row(sum(sm) / len(sm), sum(sm), len(sm))
    # lexical diversity on the eligible lowercase sequence
    seq = [t.text for t in el]
    if short or len(seq) < MIN_LEX:
        why = "too_few_eligible_words" if n else "zero_denominator"
        res["mattr50"] = _row(reason=why if short else "too_short")
        res["mtld"] = _row(reason=why if short else "too_short")
    else:
        m = mattr(seq, 50)
        res["mattr50"] = _row(m, m * (len(seq) - 49), len(seq) - 49)
        res["mtld"] = _row(mtld(seq), None, None, None if mtld(seq) is not None else "no_factor")
    # word frequency
    if short:
        res["log_word_freq"] = _row(reason="too_few_eligible_words" if n else "zero_denominator")
    else:
        zs = [zipf(t.text) for t in el if t.pos in CONTENT_POS and t.text.isalpha()]
        zs = [z for z in zs if z > 0]
        res["log_word_freq"] = _row(sum(zs) / len(zs), sum(zs), len(zs)) if zs else _row(reason="zero_denominator")
    # turn features
    if not turns:
        for f in ("mean_turn_length", "question_rate", "speech_rate"):
            res[f] = _row(reason="zero_denominator")
    else:
        w = sum(t.n_eligible for t in turns)
        res["mean_turn_length"] = _row(w / len(turns), w, len(turns))
        q = sum(1 for t in turns if t.ends_q)
        res["question_rate"] = _row(q / len(turns), q, len(turns))
        ok = [t for t in turns if t.start is not None and t.end is not None and t.end > t.start]
        dur = sum(t.end - t.start for t in ok)
        words = sum(t.n_eligible for t in ok)
        res["speech_rate"] = _row(words / (dur / 60.0), words, dur / 60.0) if ok and dur > 0 else _row(reason="invalid_timing")
    return res


# ----------------------------------------------------------------------------- sessions, dates
def to_day_offset(value, origin: dt.date, lo: dt.date | None = None, hi: dt.date | None = None) -> int:
    """Epoch milliseconds (int/float) or ISO date string to day offset from origin. Raises ValueError if invalid."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        raise ValueError("missing date")
    try:
        if isinstance(value, str) and value.strip().isdigit():
            value = int(value)          # SPoRC stores epoch milliseconds as a digit string
        if isinstance(value, (int, float)):
            d = dt.datetime.fromtimestamp(value / 1000.0, dt.timezone.utc).date()
        else:
            d = dt.date.fromisoformat(str(value)[:10])
    except (ValueError, OverflowError, OSError) as e:
        raise ValueError(f"invalid date: {e}") from None
    if (lo and d < lo) or (hi and d > hi):
        raise ValueError("date outside allowed range")
    return (d - origin).days


def check_unique_sessions(rows):
    """rows: iterable of (person_id, session_id). Raises ValueError on a duplicate; never drops silently."""
    seen = set()
    for r in rows:
        k = tuple(r)
        if k in seen:
            raise ValueError("duplicate session")
        seen.add(k)
    return len(seen)


# ----------------------------------------------------------------------------- episode pipeline
def load_nlp():
    import spacy
    ner = spacy.load("en_core_web_sm", disable=["tagger", "parser", "attribute_ruler", "lemmatizer"])
    full = spacy.load("en_core_web_sm", disable=["ner", "lemmatizer"])
    return ner, full


def ends_with_q(text: str) -> bool:
    return text.rstrip(" \"')]").endswith("?")


def ends_with_punct(text: str) -> bool:
    return text.rstrip(" \"')]")[-1:] in (".", "?", "!") if text.strip() else False


def process_episode(turn_rows, nlp, window=WINDOW, zipf=_zipf, redaction_log=None):
    """turn_rows: list of dict(text, start, end) in order. Returns (n_words, windows, stats).
    windows: list of (start, end, {fid: row}). stats: counts of redactions by type, turns, punctuated turns.
    redaction_log: optional list; appended (turn, type, original) for the local audit file."""
    ner, full = nlp
    texts = [normalize(r["text"]) for r in turn_rows]
    pre, found = [], []
    for t in texts:
        p, f = regex_redact(t)
        pre.append(p); found.append(f)
    ner_docs = list(ner.pipe(pre, batch_size=64))
    red = []
    for i, (p, d) in enumerate(zip(pre, ner_docs)):
        r, f = ner_redact(p, d)
        red.append(r); found[i] = found[i] + f
    counts = {t: 0 for t in PH_TYPES}
    stream, turns, sent_base = [], [], 0
    for i, (doc, rt) in enumerate(zip(full.pipe(red, batch_size=64), turn_rows)):
        toks, sent_base = doc_to_toks(doc, i, sent_base)
        if not toks:
            continue
        turns.append(TurnInfo(i, len(stream), sum(1 for t in toks if t.eligible),
                              ends_with_q(texts[i]), ends_with_punct(texts[i]),
                              rt.get("start"), rt.get("end")))
        stream.extend(toks)
        for ty, orig in found[i]:
            counts[ty] += 1
            if redaction_log is not None:
                redaction_log.append((i, ty, orig, len(stream) - len(toks)))
    wins = []
    for s, e in make_windows(len(stream), window):
        wt = [t for t in turns if s <= t.first < e]
        wins.append((s, e, compute_window_features(stream[s:e], wt, zipf=zipf), stream[s:e]))
    stats = {"turns": len(turns), "punct_turns": sum(1 for t in turns if t.ends_punct),
             "redactions": counts, "words": len(stream)}
    return len(stream), wins, stats


def sentence_stats(win_toks):
    """Segmentation proxy for one window: mean words per sentence and share of tokens in sentences >= 3 words."""
    per = {}
    for t in win_toks:
        per[(t.turn, t.sent)] = per.get((t.turn, t.sent), 0) + 1
    return sum(per.values()) / len(per), len(per)


# ----------------------------------------------------------------------------- driver
def run(root: Path):
    import polars as pl
    import pyarrow.parquet as pq
    from audit_sporc import load_cfg
    cfg = load_cfg(root)
    t0 = time.time()
    coh = list(csv.DictReader(open(root / "data/derived/pilot_cohort.csv")))
    km = pl.read_csv(root / "data/private/key_map.csv")
    ep = dict(zip(km.filter(pl.col("kind") == "episode")["study_key"], km.filter(pl.col("kind") == "episode")["corpus_id"]))
    hn = dict(zip(km.filter(pl.col("kind") == "host")["study_key"], km.filter(pl.col("kind") == "host")["host_name_normalized"]))
    ec = pl.read_parquet(root / "data/sporc/metadata/episode_catalog.parquet", columns=["episode_id", "podcast_id", "episode_date"])
    e2p = dict(zip(ec["episode_id"], ec["podcast_id"]))
    e2d = dict(zip(ec["episode_id"], ec["episode_date"]))
    check_unique_sessions((r["host_key"], r["episode_key"]) for r in coh)
    nlp = load_nlp()
    rows, sess, plog, segs = [], [], [], []
    punct_turns = all_turns = 0
    red_tot = {t: 0 for t in PH_TYPES}
    cache = {}
    cfgp = cfg["p1"]
    origin = dt.date.fromisoformat(cfgp["window_start"])
    date_mismatch = 0
    for n, r in enumerate(coh):
        e = ep[r["episode_key"]]
        pid = e2p[e]
        if pid not in cache:
            cache.clear()
            cache[pid] = pq.read_table(root / f"data/audit_cache/{pid}.parquet").to_pandas()
        t = cache[pid]
        t = t[(t.episode_id == e) & (t.turn_text.str.strip() != "")].sort_values("turn_count")
        host = hn[r["host_key"]].lower()
        t = t[t.inferred_speaker_name.str.lower().str.strip() == host]
        turn_rows = [{"text": x.turn_text, "start": float(x.start_time), "end": float(x.end_time)} for x in t.itertuples()]
        try:
            off = to_day_offset(e2d[e], origin, origin, dt.date.fromisoformat(cfgp["window_end"]))
            if off // 7 != int(r["week"]):
                date_mismatch += 1
        except ValueError:
            date_mismatch += 1
        log = []
        nw, wins, st = process_episode(turn_rows, nlp, redaction_log=log)
        for tt in PH_TYPES:
            red_tot[tt] += st["redactions"][tt]
        punct_turns += st["punct_turns"]; all_turns += st["turns"]
        win_end = (nw // WINDOW) * WINDOW
        for (turn_i, ty, orig, first_word) in log:
            if first_word < win_end:
                plog.append((r["episode_key"], turn_i, ty, orig))
        sess.append({"corpus": "sporc", "person_id": r["host_key"], "group_id": r["show_key"], "session_id": r["episode_key"],
                     "day_offset": int(r["day_offset"]), "own_words": nw, "identity_confidence": r["confidence_tier"],
                     "eligible": nw >= WINDOW, "exclusion_reason": None if nw >= WINDOW else "fewer_than_500_host_words",
                     "n_turns": st["turns"], "host_turns_matched": len(turn_rows)})
        for wi, (s, en, feats, wt) in enumerate(wins):
            wid = f"{r['episode_key']}-W{wi:03d}"
            spl, nsent = sentence_stats(wt)
            segs.append({"person_id": r["host_key"], "session_id": r["episode_key"], "window_id": wid,
                         "words_per_sentence": spl, "n_sentences": nsent})
            for fid in FEATURES:
                f = feats[fid]
                rows.append({"corpus": "sporc", "person_id": r["host_key"], "session_id": r["episode_key"], "window_id": wid,
                             "start_token": s, "end_token": en, "token_count": en - s, "feature_id": fid,
                             "value": f["value"], "numerator": f["numerator"], "denominator": f["denominator"],
                             "valid": f["valid"], "invalid_reason": f["invalid_reason"]})
        if (n + 1) % 25 == 0:
            print(f"{n + 1}/{len(coh)} episodes, {len(rows)} rows, {time.time() - t0:.0f}s", flush=True)
    out = root / "data/derived"
    wdf = pl.DataFrame(rows, schema_overrides={"numerator": pl.Float64, "denominator": pl.Float64, "value": pl.Float64}, infer_schema_length=None)
    # exact token counts, unique keys, non-overlap
    assert (wdf["end_token"] - wdf["start_token"] == WINDOW).all() and (wdf["token_count"] == WINDOW).all()
    assert wdf.select(["window_id", "feature_id"]).is_unique().all()
    wdf.write_parquet(out / "windows.parquet")
    pl.DataFrame(sess, infer_schema_length=None).write_parquet(out / "sessions.parquet")
    pl.DataFrame(segs, infer_schema_length=None).write_parquet(out / "segmentation.parquet")
    priv = root / "data/private/redaction_log.csv"
    with open(priv, "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["episode_key", "turn", "type", "original"]); w.writerows(plog)
    os.chmod(priv, 0o600)
    from importlib.metadata import version
    man = {"script": "src/extract_features.py", "sporc_revision": cfg["sporc"]["revision"], "window": WINDOW,
           "min_eligible": MIN_ELIGIBLE, "episodes": len(coh), "windows": int(wdf["window_id"].n_unique()),
           "rows": wdf.height, "redactions_in_episodes": red_tot, "turns": all_turns, "punctuated_turns": punct_turns,
           "date_week_mismatches": date_mismatch, "runtime_s": round(time.time() - t0, 1),
           "versions": {p: version(p) for p in ["spacy", "en-core-web-sm", "wordfreq", "lexicalrichness", "polars", "pyarrow"]},
           "python": sys.version.split()[0], "seeds": "none (deterministic)"}
    json.dump(man, open(root / "pilot/p3_run_manifest.json", "w"), indent=1)
    print(json.dumps(man))


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).parent))
    run(Path(__file__).resolve().parent.parent)
