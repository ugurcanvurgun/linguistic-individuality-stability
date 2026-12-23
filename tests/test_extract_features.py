import datetime as dt
import random
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import extract_features as ef  # noqa: E402
from extract_features import TurnInfo, compute_window_features, mk  # noqa: E402

FAKE_ZIPF = {"think": 5, "dog": 4, "cat": 4, "house": 5, "big": 5, "really": 6, "like": 6, "slowly": 3}


def fz(w):
    return FAKE_ZIPF.get(w, 0.0)


def fx(words, turns=(), **kw):
    kw.setdefault("min_eligible", 1)
    return compute_window_features(mk(words), list(turns), zipf=fz, **kw)


# Fixture A, worked by hand. 20 tokens, one placeholder, so 19 eligible words.
A = [("I", "PRON", "PRP"), ("think", "VERB"), ("the", "DET"), ("dog", "NOUN"), ("and", "CCONJ"),
     ("my", "PRON", "PRP$"), ("cat", "NOUN"), ("are", "AUX"), ("in", "ADP"), ("a", "DET"), ("big", "ADJ"),
     ("house", "NOUN"), ("because", "SCONJ"), ("we", "PRON", "PRP"), ("really", "ADV"), ("like", "VERB"),
     ("it", "PRON", "PRP"), ("xxpersonxx", "PROPN"), ("um", "INTJ"), ("slowly", "ADV")]
# dependency fixture: "the dog barked loudly" (distances 1,1,1) and "I saw the dog" (1,1,2)
DEP = [("the", "DET", "DT", 1, "det"), ("dog", "NOUN", "NN", 2, "nsubj"), ("barked", "VERB", "VBD", 2, "ROOT"),
       ("loudly", "ADV", "RB", 2, "advmod")]
DEP2 = [("I", "PRON", "PRP", 5, "nsubj"), ("saw", "VERB", "VBD", 5, "ROOT"), ("the", "DET", "DT", 7, "det"),
        ("dog", "NOUN", "NN", 5, "dobj")]


def dep_window():
    toks = mk(DEP, sent=0) + mk(DEP2, sent=1, start_idx=4)
    return compute_window_features(toks, [], min_eligible=1, zipf=fz)


def alt(n):
    return [("a" if i % 2 == 0 else "b", "NOUN") for i in range(n)]


TURNS = [TurnInfo(0, 0, 10, False, True, 0.0, 6.0), TurnInfo(1, 10, 20, True, True, 10.0, 34.0),
         TurnInfo(2, 30, 30, False, False, 40.0, 40.0)]


def fixture_results():
    a = fx(A)
    d = dep_window()
    m = fx(alt(60))
    t = fx([], TURNS)
    t1 = t  # turn fixture uses an empty token window on purpose; turn features do not depend on tokens
    out = {
        "pronoun_rate": (a["pronoun_rate"]["value"], 3 / 19),
        "fps_share": (a["fps_share"]["value"], 0.5),
        "article_rate": (a["article_rate"]["value"], 2 / 19),
        "preposition_rate": (a["preposition_rate"]["value"], 1 / 19),
        "conjunction_rate": (a["conjunction_rate"]["value"], 2 / 19),
        "noun_rate": (a["noun_rate"]["value"], 3 / 19),
        "verb_rate": (a["verb_rate"]["value"], 2 / 19),
        "adjective_rate": (a["adjective_rate"]["value"], 1 / 19),
        "adverb_rate": (a["adverb_rate"]["value"], 2 / 19),
        "dep_length": (d["dep_length"]["value"], 7 / 6),
        "mattr50": (m["mattr50"]["value"], 0.04),
        "mtld": (m["mtld"]["value"], 3.0),
        "log_word_freq": (a["log_word_freq"]["value"], 4.75),
        "mean_turn_length": (t1["mean_turn_length"]["value"], 20.0),
        "question_rate": (t1["question_rate"]["value"], 1 / 3),
        "filler_rate": (a["filler_rate"]["value"], 1000 / 19),
        "speech_rate": (t1["speech_rate"]["value"], 60.0),
    }
    return out


RES = fixture_results()


@pytest.mark.parametrize("fid", ef.FEATURES)
def test_fixture(fid):
    got, want = RES[fid]
    assert got == pytest.approx(want, rel=1e-12)


def test_fixture_numerators_and_denominators():
    a = fx(A)
    assert (a["pronoun_rate"]["numerator"], a["pronoun_rate"]["denominator"]) == (3, 19)
    assert (a["fps_share"]["numerator"], a["fps_share"]["denominator"]) == (2, 4)
    assert (a["log_word_freq"]["numerator"], a["log_word_freq"]["denominator"]) == (38, 8)


def test_mattr_hand_worked_small():
    # a b a c b a, window 3: windows aba=2/3, bac=1, acb=1, cba=1 -> mean 11/12
    assert ef.mattr("a b a c b a".split(), 3) == pytest.approx(11 / 12)


def test_mtld_hand_worked_small():
    # a b c d a b c d a b c d: two full factors of length 6 in each direction -> 6.0
    assert ef.mtld("a b c d a b c d a b c d".split()) == pytest.approx(6.0)


def _words(seed, n, vocab):
    r = random.Random(seed)
    def name(k):  # letters only: the reference library strips digits
        return "w" + "".join(chr(97 + int(c)) for c in str(k))
    return [name(r.randrange(vocab)) for _ in range(n)]


@pytest.mark.parametrize("fid", ["mattr50", "mtld"])
def test_reference(fid):
    from lexicalrichness import LexicalRichness
    for seed, n, v in [(1, 120, 15), (2, 300, 60), (3, 500, 120), (4, 450, 40), (5, 500, 300), (6, 200, 8)]:
        ws = _words(seed, n, v)
        lr = LexicalRichness(" ".join(ws))
        if fid == "mattr50":
            assert ef.mattr(ws, 50) == pytest.approx(lr.mattr(window_size=50), rel=1e-12)
        else:
            assert ef.mtld(ws) == pytest.approx(lr.mtld(threshold=0.72), rel=1e-12)


def test_her_possessive_decided_by_tag():
    w = fx([("I", "PRON", "PRP"), ("saw", "VERB"), ("her", "PRON", "PRP"), ("and", "CCONJ"), ("her", "PRON", "PRP$")])
    assert w["pronoun_rate"]["numerator"] == 2  # I and object "her"; possessive "her" excluded
    assert w["fps_share"]["denominator"] == 3


@pytest.mark.parametrize("fid", ef.FEATURES)
def test_zero_denominators(fid):
    r = fx([("xxpersonxx", "PROPN")] * 5)   # nothing eligible, no turns
    assert r[fid]["valid"] is False
    assert r[fid]["value"] is None
    assert r[fid]["invalid_reason"] == "zero_denominator"


def test_zero_denominator_specific_cases():
    r = fx([("dog", "NOUN"), ("barked", "VERB")] * 30)
    assert r["fps_share"]["invalid_reason"] == "zero_denominator"      # no pronouns at all
    assert r["pronoun_rate"]["value"] == 0.0                           # zero numerator is a valid zero
    r = fx([("the", "DET"), ("of", "ADP")] * 30)
    assert r["log_word_freq"]["invalid_reason"] == "zero_denominator"  # no content words
    assert r["dep_length"]["invalid_reason"] == "zero_denominator"     # no arcs
    r = fx([("a", "DET")] * 5, turns=[TurnInfo(0, 0, 5, False, True, 3.0, 2.0)])
    assert r["speech_rate"]["invalid_reason"] == "invalid_timing"


@pytest.mark.parametrize("fid", ef.FEATURES[:13] + ["filler_rate"])
def test_short_text_default_gate(fid):
    r = compute_window_features(mk(A), [], zipf=fz)   # 19 eligible < MIN_ELIGIBLE
    assert r[fid]["valid"] is False and r[fid]["invalid_reason"] in ("too_few_eligible_words", "zero_denominator")
    assert r["pronoun_rate"]["invalid_reason"] == "too_few_eligible_words"


def test_short_text_lexical_minimum():
    r = fx(alt(49))
    assert r["mattr50"]["invalid_reason"] == "too_short" and r["mtld"]["invalid_reason"] == "too_short"
    assert fx(alt(50))["mattr50"]["valid"]


def test_placeholders_excluded_from_lexical_and_denominators():
    base = alt(60)
    with_ph = base[:30] + [("xxpersonxx", "PROPN")] * 10 + base[30:]
    a, b = fx(base), fx(with_ph)
    assert a["mattr50"]["value"] == b["mattr50"]["value"] and a["mtld"]["value"] == b["mtld"]["value"]
    assert b["noun_rate"]["denominator"] == 60 and b["noun_rate"]["value"] == 1.0


# ----------------------------------------------------------------------------- windows, sessions, dates
def test_windows_exact_and_non_overlapping():
    w = ef.make_windows(1170)
    assert w == [(0, 500), (500, 1000)]
    assert ef.make_windows(499) == [] and ef.make_windows(500) == [(0, 500)]
    assert all(a[1] <= b[0] for a, b in zip(w, w[1:]))


def test_duplicate_sessions_rejected():
    assert ef.check_unique_sessions([("p1", "s1"), ("p1", "s2"), ("p2", "s1")]) == 3
    with pytest.raises(ValueError):
        ef.check_unique_sessions([("p1", "s1"), ("p1", "s1")])


@pytest.mark.parametrize("bad", [None, float("nan"), "not a date", "2020-13-45", 1e30, -1e30,
                                 "2019-01-01", "2021-01-01"])
def test_invalid_dates(bad):
    o = dt.date(2020, 5, 1)
    with pytest.raises(ValueError):
        ef.to_day_offset(bad, o, dt.date(2020, 5, 1), dt.date(2020, 6, 30))


def test_valid_dates():
    o = dt.date(2020, 5, 1)
    assert ef.to_day_offset("2020-05-08", o) == 7


def test_valid_dates_exact():
    o = dt.date(2020, 5, 1)
    assert ef.to_day_offset("1588852800000", o) == 6   # digit string of epoch milliseconds
    assert ef.to_day_offset(1588852800000, o) == 6


# ----------------------------------------------------------------------------- redaction and pipeline (spaCy)
@pytest.fixture(scope="module")
def nlp():
    return ef.load_nlp()


def test_regex_redaction():
    t, f = ef.regex_redact("mail me at jane.doe@example.com or call 1-800-555-1234 or visit www.example.org/page now")
    assert sorted(x[0] for x in f) == ["EMAIL", "PHONE", "URL"]
    assert "@" not in t and "555" not in t and "example" not in t
    assert ef.SENTINEL["EMAIL"] in t and ef.SENTINEL["PHONE"] in t and ef.SENTINEL["URL"] in t


def test_regex_leaves_ordinary_numbers():
    s = "in 2020 we sold 1,000 units and 3.5 million downloads"
    assert ef.regex_redact(s)[0] == s


def test_one_placeholder_per_span_and_exact_counts(nlp):
    n, wins, st = ef.process_episode([{"text": "I met John Smith in Paris yesterday.", "start": 0.0, "end": 4.0}], nlp)
    assert n == 6                       # i met [PERSON] in [GPE] yesterday: each span is one token
    assert st["redactions"]["PERSON"] == 1 and st["redactions"]["GPE"] == 1
    assert ef.PLACEHOLDER["PERSON"] == "[PERSON]" and len(set(ef.PLACEHOLDER.values())) == 8


def test_clitics_and_punctuation_not_counted(nlp):
    n, _, _ = ef.process_episode([{"text": "Well, it's fine, isn't it? I don't know!", "start": 0.0, "end": 3.0}], nlp)
    assert n == 8   # well it fine is it i do know ("'s" and "n't" attach to the preceding word)


def test_pipeline_windows_and_determinism(nlp):
    turns = [{"text": "The quick brown fox jumps over the lazy dog today. " * 117, "start": 0.0, "end": 60.0}]
    r1 = ef.process_episode(turns, nlp)
    r2 = ef.process_episode(turns, nlp)
    assert r1[0] == 1170
    assert [(w[0], w[1]) for w in r1[1]] == [(0, 500), (500, 1000)]
    assert [(w[0], w[1], w[2]) for w in r1[1]] == [(w[0], w[1], w[2]) for w in r2[1]]   # deterministic rerun
    f = r1[1][0][2]
    assert f["mean_turn_length"]["valid"] and f["pronoun_rate"]["value"] == 0.0
