"""The 21 registry primary features for CANDOR, computed per person per conversation from redacted text.
Registry: the analysis plan, section 6. Gate thresholds below were written BEFORE any feature was computed.

FIXED RULES
Unit: all of one person's own NaturalTurn main turns in one eligible conversation, after first/last-turn trimming
  (step 2). No 500-word windows here; one value per feature per person-conversation.
Tokens: spaCy en_core_web_sm (tagger on; parser, NER, lemmatizer off). A word token has a letter or digit and is not a
  clitic piece (n't 's 'm 're 've 'll 'd). Redaction placeholders ([PERSON] ...) are swapped for sentinel words before
  tokenising and are never eligible.
Eligible words E = word tokens that are neither placeholders nor fillers (um class, uh class). Fillers and
  placeholders are excluded from every lexical feature and denominator (registry section 6).
Clitic pieces are not words (not in any denominator) but count in numerators when their host word is eligible:
  n't is a negation, 'm 're 've 'll 'd (and 's tagged AUX) are auxiliaries.
Filler rate and um ratio: filler tokens F = um class + uh class; filler rate = 1000 F / (E + F), i.e. the denominator
  keeps fillers but drops placeholders. um class = um, umm, uhm...; uh class = uh, uhh...
Speech rate = own word tokens (all, including fillers and placeholders) / own speaking minutes, speaking time = sum of
  (stop - start) over own main turns (turn times, not word times).
Mean turn length = own word tokens per own main turn.
Speaking share = own words / (own + partner words), own words from the step 2 count (regex tokens).
Backchannel rate = 100 * own backchannel words / partner own words (step 2 counts).
Log word frequency: wordfreq Zipf for eligible content words (NOUN VERB ADJ ADV, alphabetic); Zipf 0 (unknown) dropped.
  DEVIATION: the registry names SUBTLEX-US; it is not installed locally, wordfreq 'en' is used instead.
Validity: text features need E >= MIN_ELIGIBLE (500). MATTR-50 needs >= 50 eligible tokens. A zero denominator makes the
  value invalid (um ratio at zero fillers: numerator and denominator kept, value empty). No imputation.
Word lists are fixed below (closed class; not LIWC).
"""
from __future__ import annotations
import math
import re
from dataclasses import dataclass

MIN_ELIGIBLE = 500
CLITICS = {"n't", "'s", "'m", "'re", "'ve", "'ll", "'d"}
AUX_CLITICS = {"'m", "'re", "'ve", "'ll", "'d"}
PH_TYPES = ["PERSON", "GPE", "LOC", "ORG", "FAC", "EMAIL", "PHONE", "URL"]
SENTINEL = {t: f"xx{t.lower()}xx" for t in PH_TYPES}
SENT2TYPE = {v: k for k, v in SENTINEL.items()}
PH_RE = re.compile(r"\[(" + "|".join(PH_TYPES) + r")\]")
UM_RE = re.compile(r"^um+$|^uhm+$")
UH_RE = re.compile(r"^uh+$")

I_WORDS = {"i", "me", "my", "mine", "myself"}
WE_WORDS = {"we", "us", "our", "ours", "ourselves"}
YOU_WORDS = {"you", "your", "yours", "yourself", "yourselves"}
OTHER_PERSONAL = {"he", "him", "his", "himself", "she", "her", "hers", "herself", "they", "them", "their",
                  "theirs", "themselves", "it", "its", "itself"}
PERSONAL_ALL = I_WORDS | WE_WORDS | YOU_WORDS | OTHER_PERSONAL
ARTICLES = {"a", "an", "the"}
PREPOSITIONS = {"of", "in", "to", "for", "with", "on", "at", "by", "from", "about", "into", "over", "after",
                "under", "above", "below", "between", "among", "through", "during", "before", "around", "against",
                "without", "within", "along", "across", "behind", "beyond", "toward", "towards", "upon", "until",
                "since", "near", "off", "onto", "beside", "besides", "beneath", "inside", "outside", "throughout",
                "despite", "except", "per", "via"}
AUXILIARIES = {"am", "is", "are", "was", "were", "be", "been", "being", "have", "has", "had", "having", "do", "does",
               "did", "will", "would", "can", "could", "shall", "should", "may", "might", "must"}
AUX_STUBS = {"ai", "ca", "wo", "sha"}   # ai n't, ca n't, wo n't, sha n't (spaCy splits these)
NEGATIONS = {"not", "n't", "no", "never", "nothing", "nobody", "none", "neither", "nor"}
CONJUNCTIONS = {"and", "but", "or", "nor", "so", "yet", "because", "although", "though", "while", "whereas", "if",
                "unless", "whether", "when", "whenever", "once", "as"}
CONTENT_POS = {"NOUN", "VERB", "ADJ", "ADV"}

FEATURES = ["i_rate", "we_rate", "you_rate", "pronoun_rate", "article_rate", "preposition_rate", "auxiliary_rate",
            "negation_rate", "conjunction_rate", "noun_rate", "verb_rate", "adjective_rate", "adverb_rate",
            "mattr50", "log_word_freq", "speech_rate", "filler_rate", "um_ratio", "mean_turn_length",
            "speaking_share", "backchannel_rate"]
# plausible ranges, fixed before computing (inclusive). Gate: every valid value inside and valid share >= 0.95.
RANGES = {
    "i_rate": (0.0, 0.20), "we_rate": (0.0, 0.10), "you_rate": (0.0, 0.15), "pronoun_rate": (0.02, 0.35),
    "article_rate": (0.0, 0.20), "preposition_rate": (0.02, 0.25), "auxiliary_rate": (0.03, 0.25),
    "negation_rate": (0.0, 0.10), "conjunction_rate": (0.02, 0.25), "noun_rate": (0.05, 0.35),
    "verb_rate": (0.05, 0.30), "adjective_rate": (0.0, 0.15), "adverb_rate": (0.02, 0.25), "mattr50": (0.40, 1.0),
    "log_word_freq": (3.5, 6.5), "speech_rate": (60.0, 350.0), "filler_rate": (0.0, 200.0), "um_ratio": (0.0, 1.0),
    "mean_turn_length": (1.0, 500.0), "speaking_share": (0.05, 0.95), "backchannel_rate": (0.0, 100.0),
}
MIN_VALID_SHARE = 0.95
POS_FEATURES = {"noun_rate": "NOUN", "verb_rate": "VERB", "adjective_rate": "ADJ", "adverb_rate": "ADV"}
POS_MIN_PRECISION = 0.85       # per tag, on 50 hand-checked tokens per tag
REDACTION_MIN_PRECISION = 0.90  # of 50 audited spans, correct + type_mismatch count as correct
NO_TEXT_FEATURES = {"speaking_share", "backchannel_rate"}   # computed from counts only; the redaction audit does not apply


@dataclass
class Tok:
    text: str                  # lowercase surface form (sentinel for placeholders)
    pos: str
    word: bool                 # False for clitic pieces
    ph: str | None = None      # placeholder type
    filler: str | None = None  # "um" / "uh" / None
    host_ok: bool = True       # clitic: its host word is eligible
    nt_next: bool = False      # next token is n't

    @property
    def eligible_word(self) -> bool:
        return self.word and self.ph is None and self.filler is None


def swap_placeholders(text: str) -> str:
    return PH_RE.sub(lambda m: f" {SENTINEL[m.group(1)]} ", text)


def filler_kind(low: str):
    if UM_RE.match(low):
        return "um"
    if UH_RE.match(low):
        return "uh"
    return None


def tokenize(doc) -> list[Tok]:
    """spaCy doc (text already passed through swap_placeholders) to Tok list."""
    toks: list[Tok] = []
    prev_ok = True
    for t in doc:
        if t.is_space or t.is_punct or not any(c.isalnum() for c in t.text):
            continue
        low = t.text.lower()
        clitic = low in CLITICS or low.startswith("'")
        if clitic:
            toks.append(Tok(low, t.pos_, False, host_ok=prev_ok))
            continue
        ph = SENT2TYPE.get(low)
        fk = None if ph else filler_kind(low)
        toks.append(Tok(low, t.pos_, True, ph, fk))
        prev_ok = ph is None and fk is None
    for a, b in zip(toks, toks[1:]):
        a.nt_next = b.text == "n't"
    return toks


def _is_aux(t: Tok) -> bool:
    if t.word:
        return t.text in AUXILIARIES or (t.text in AUX_STUBS and t.nt_next)
    return t.text in AUX_CLITICS or (t.text == "'s" and t.pos == "AUX")


def _is_neg(t: Tok) -> bool:
    return t.text in NEGATIONS and (t.word or t.text == "n't")


def mattr(seq, w=50):
    if len(seq) < w:
        return None
    ttrs = [len(set(seq[i:i + w])) / w for i in range(len(seq) - w + 1)]
    return sum(ttrs) / len(ttrs)


def _zipf(word: str) -> float:
    from wordfreq import zipf_frequency
    return zipf_frequency(word, "en")


def _row(value=None, num=None, den=None, reason=None):
    ok = reason is None and value is not None and not (isinstance(value, float) and math.isnan(value))
    return dict(value=value if ok else None, num=num, den=den, valid=bool(ok), reason=None if ok else (reason or "undefined"))


def session_features(toks, n_turns, speak_s, own_words, partner_words, bc_words, zipf=_zipf, min_eligible=MIN_ELIGIBLE):
    """toks: Tok list for all of one person's own main turns in one conversation (in order).
    n_turns: own main turns; speak_s: summed own turn durations (s); own_words / partner_words / bc_words: step 2 counts.
    Returns {feature: dict(value, num, den, valid, reason)}."""
    el = [t for t in toks if t.eligible_word]
    E = len(el)
    fillers = [t for t in toks if t.word and t.ph is None and t.filler]
    F = len(fillers)
    host = [t for t in toks if (t.word and t.eligible_word) or (not t.word and t.host_ok)]
    short = E < min_eligible
    res = {}

    def rate(fid, pred):
        if E == 0:
            res[fid] = _row(reason="zero_denominator")
        elif short:
            res[fid] = _row(reason="too_few_eligible_words")
        else:
            k = sum(1 for t in host if pred(t))
            res[fid] = _row(k / E, k, E)

    rate("i_rate", lambda t: t.word and t.text in I_WORDS)
    rate("we_rate", lambda t: t.word and t.text in WE_WORDS)
    rate("you_rate", lambda t: t.word and t.text in YOU_WORDS)
    rate("pronoun_rate", lambda t: t.word and t.text in PERSONAL_ALL)
    rate("article_rate", lambda t: t.word and t.text in ARTICLES)
    rate("preposition_rate", lambda t: t.word and t.text in PREPOSITIONS)
    rate("auxiliary_rate", _is_aux)
    rate("negation_rate", _is_neg)
    rate("conjunction_rate", lambda t: t.word and t.text in CONJUNCTIONS)
    rate("noun_rate", lambda t: t.word and t.pos == "NOUN")
    rate("verb_rate", lambda t: t.word and t.pos == "VERB")
    rate("adjective_rate", lambda t: t.word and t.pos == "ADJ")
    rate("adverb_rate", lambda t: t.word and t.pos == "ADV")
    seq = [t.text for t in el]
    if E == 0:
        res["mattr50"] = _row(reason="zero_denominator")
    elif short or len(seq) < 50:
        res["mattr50"] = _row(reason="too_few_eligible_words")
    else:
        m = mattr(seq, 50)
        res["mattr50"] = _row(m, m * (len(seq) - 49), len(seq) - 49)
    if short:
        res["log_word_freq"] = _row(reason="too_few_eligible_words" if E else "zero_denominator")
    else:
        zs = [zipf(t.text) for t in el if t.pos in CONTENT_POS and t.text.isalpha()]
        zs = [z for z in zs if z > 0]
        res["log_word_freq"] = _row(sum(zs) / len(zs), sum(zs), len(zs)) if zs else _row(reason="zero_denominator")
    all_words = sum(1 for t in toks if t.word)
    if speak_s and speak_s > 0 and all_words:
        res["speech_rate"] = _row(all_words / (speak_s / 60.0), all_words, speak_s / 60.0)
    else:
        res["speech_rate"] = _row(reason="invalid_timing")
    non_ph = E + F
    res["filler_rate"] = _row(1000.0 * F / non_ph, F, non_ph) if non_ph else _row(reason="zero_denominator")
    um = sum(1 for t in fillers if t.filler == "um")
    res["um_ratio"] = _row(um / F, um, F) if F else _row(None, um, F, "zero_fillers")
    res["mean_turn_length"] = _row(all_words / n_turns, all_words, n_turns) if n_turns else _row(reason="zero_denominator")
    tot = own_words + partner_words
    res["speaking_share"] = _row(own_words / tot, own_words, tot) if tot else _row(reason="zero_denominator")
    res["backchannel_rate"] = (_row(100.0 * bc_words / partner_words, bc_words, partner_words)
                               if partner_words else _row(reason="zero_denominator"))
    return res
