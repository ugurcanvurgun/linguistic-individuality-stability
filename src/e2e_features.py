"""Window features for the end-to-end run (re-pilot v2, R7): NO redaction; tokens tagged PROPN by the pinned spaCy tagger
(en_core_web_sm, tagger only) are dropped from the word stream before windows are cut, so they are in no feature and no denominator.
FIXED RULES (written before the end-to-end run; R7 only requires that the code runs on real data without errors)
  Word token = has a letter or digit, not a clitic piece (n't 's 'm 're 've 'll 'd). PROPN words are dropped (with their clitics).
  A window = exactly N consecutive kept words of one person-call (CANDOR) or one episode (SPoRC); the remainder is dropped.
  Minute tag = time of the middle word (index N // 2), linear within each turn part (as in src/candor/run_v2_gates.py).
  Fillers (um class, uh class) are words of the window but not eligible words; eligible E = kept words that are not fillers.
  Rate features = count / E (numerator and denominator kept); a window with E < 60% of N is invalid (no imputation).
  Clitic pieces count in numerators when their host word is kept (n't negation; 'm 're 've 'll 'd and AUX-tagged 's auxiliaries).
  Word lists: src/candor/features.py (closed class, not LIWC). Log word frequency: wordfreq Zipf over content words
  (NOUN VERB ADJ ADV, alphabetic, Zipf > 0), mean. filler rate = 1000 * (um + uh) / E; um ratio = um / (um + uh), invalid at zero fillers.
  Speech rate and backchannel rate need call timing and are added by the CANDOR builder (src/e2e_pilot.py).
Features (registry v4): CANDOR 16 (TEXT_FEATURES + filler_rate + um_ratio + speech_rate + backchannel_rate); SPoRC the 12 TEXT_FEATURES.
"""
from __future__ import annotations
import math
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "candor"))
import features as cf  # noqa: E402  (src/candor/features.py word lists)
MIN_ELIGIBLE_SHARE = 0.6
TEXT_FEATURES = ["i_rate", "we_rate", "you_rate", "pronoun_rate", "preposition_rate", "auxiliary_rate", "negation_rate",
                 "conjunction_rate", "noun_rate", "verb_rate", "adverb_rate", "log_word_freq"]
CANDOR_FEATURES = TEXT_FEATURES + ["speech_rate", "filler_rate", "um_ratio", "backchannel_rate"]
SPORC_FEATURES = list(TEXT_FEATURES)
CLITICS = cf.CLITICS
def _zipf(word: str) -> float:
    from wordfreq import zipf_frequency
    return zipf_frequency(word, "en")
def load_nlp():
    import spacy
    return spacy.load("en_core_web_sm", disable=["parser", "ner", "lemmatizer"])
def tag_turn(doc):
    """spaCy doc of one turn -> list of kept word records (low, pos, clitics) and the number of word tokens m (PROPN included).
    clitics = tuple of (low, pos) pieces attached to the word; clitics after a PROPN word are dropped with it."""
    words, m, last_kept = [], 0, False
    for t in doc:
        if t.is_space or t.is_punct or not any(c.isalnum() for c in t.text):
            continue
        low = t.text.lower()
        if low in CLITICS or low.startswith("'"):
            if last_kept and words and words[-1][3] == m - 1:
                words[-1][2].append((low, t.pos_))
            continue
        keep = t.pos_ != "PROPN"
        if keep:
            words.append([low, t.pos_, [], m])
        last_kept = keep
        m += 1
    return [(w[0], w[1], tuple(w[2])) for w in words], [w[3] for w in words], m
def tag_parts(nlp, parts):
    """parts: list of (text, start_s, stop_s) turn parts in order. Returns list of (word record, time in seconds)."""
    out = []
    texts = [p[0] for p in parts]
    for doc, (_, s, e) in zip(nlp.pipe(texts, batch_size=64), parts):
        words, pos, m = tag_turn(doc)
        for w, j in zip(words, pos):
            out.append((w, s + (j + 0.5) / m * (e - s)))
    return out
def cut_windows(stream, n):
    """stream: list of (word record, time). Returns list of dict(words, tag_min, t_first, t_next) for consecutive n-word windows
    (t_next = time of the next window's first word, or of this window's last word for the last window)."""
    k = len(stream) // n
    out = []
    for i in range(k):
        seg = stream[i * n:(i + 1) * n]
        t_next = stream[(i + 1) * n][1] if i + 1 < k else seg[-1][1]
        out.append(dict(words=[w for w, _ in seg], tag_min=seg[n // 2][1] / 60.0, t_first=seg[0][1], t_next=t_next))
    return out
def _row(value=None, num=None, den=None, reason=None):
    ok = reason is None and value is not None and not (isinstance(value, float) and math.isnan(value))
    return dict(value=value if ok else None, num=num, den=den, valid=bool(ok), reason=None if ok else (reason or "undefined"))
def _is_aux(w, nt_next):
    low = w[0]
    if low in cf.AUXILIARIES or (low in cf.AUX_STUBS and nt_next):
        return True
    return any(c in cf.AUX_CLITICS or (c == "'s" and p == "AUX") for c, p in w[2])
def window_features(words, n, zipf=_zipf, with_fillers=True):
    """16 (or 12) registry features' text part for one window of n kept words. Returns {feature: row}."""
    fill = [cf.filler_kind(w[0]) for w in words]
    el = [w for w, f in zip(words, fill) if f is None]
    E = len(el)
    res = {}
    short = E < MIN_ELIGIBLE_SHARE * n
    def rate(fid, pred):
        if E == 0:
            res[fid] = _row(reason="zero_denominator")
        elif short:
            res[fid] = _row(reason="too_few_eligible_words")
        else:
            k = sum(1 for w in el if pred(w))
            res[fid] = _row(k / E, k, E)
    rate("i_rate", lambda w: w[0] in cf.I_WORDS)
    rate("we_rate", lambda w: w[0] in cf.WE_WORDS)
    rate("you_rate", lambda w: w[0] in cf.YOU_WORDS)
    rate("pronoun_rate", lambda w: w[0] in cf.PERSONAL_ALL)
    rate("preposition_rate", lambda w: w[0] in cf.PREPOSITIONS)
    rate("auxiliary_rate", lambda w: _is_aux(w, any(c == "n't" for c, _ in w[2])))
    rate("negation_rate", lambda w: w[0] in cf.NEGATIONS or any(c == "n't" for c, _ in w[2]))
    rate("conjunction_rate", lambda w: w[0] in cf.CONJUNCTIONS)
    rate("noun_rate", lambda w: w[1] == "NOUN")
    rate("verb_rate", lambda w: w[1] == "VERB")
    rate("adverb_rate", lambda w: w[1] == "ADV")
    if short:
        res["log_word_freq"] = _row(reason="too_few_eligible_words" if E else "zero_denominator")
    else:
        zs = [zipf(w[0]) for w in el if w[1] in cf.CONTENT_POS and w[0].isalpha()]
        zs = [z for z in zs if z > 0]
        res["log_word_freq"] = _row(sum(zs) / len(zs), sum(zs), len(zs)) if zs else _row(reason="zero_denominator")
    if with_fillers:
        F = sum(1 for f in fill if f)
        um = sum(1 for f in fill if f == "um")
        if E == 0:
            res["filler_rate"] = _row(reason="zero_denominator")
        elif short:
            res["filler_rate"] = _row(reason="too_few_eligible_words")
        else:
            res["filler_rate"] = _row(1000.0 * F / E, F, E)
        res["um_ratio"] = _row(um / F, um, F) if F else _row(None, um, F, "zero_fillers")
    return res
