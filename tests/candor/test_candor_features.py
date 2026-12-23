"""Hand-worked fixtures for the 21 registry features. Test names test_fixture_<feature_id> feed the fixture gate."""
import sys
from pathlib import Path
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src" / "candor"))
import features as F  # noqa: E402

ZIPF = {"dog": 5.0, "run": 4.0, "big": 6.0, "fast": 3.0}


def toks(spec):
    """spec: 'word/POS' items; clitics written as 'n't/PART'. A word in SENT2TYPE is a placeholder."""
    out = []
    prev_ok = True
    for item in spec.split():
        w, pos = item.rsplit("/", 1)
        low = w.lower()
        if low in F.CLITICS or low.startswith("'"):
            out.append(F.Tok(low, pos, False, host_ok=prev_ok))
            continue
        ph = F.SENT2TYPE.get(low)
        fk = None if ph else F.filler_kind(low)
        out.append(F.Tok(low, pos, True, ph, fk))
        prev_ok = ph is None and fk is None
    for a, b in zip(out, out[1:]):
        a.nt_next = b.text == "n't"
    return out


def run(spec, n_turns=2, speak_s=60.0, own=100, partner=100, bc=5, min_eligible=1):
    return F.session_features(toks(spec), n_turns, speak_s, own, partner, bc, zipf=lambda w: ZIPF.get(w, 0.0),
                              min_eligible=min_eligible)


# 10 eligible words: i we you they the a of and not dog ; 10 eligible
TEN = "i/PRON we/PRON you/PRON they/PRON the/DET a/DET of/ADP and/CCONJ not/PART dog/NOUN"


def test_fixture_i_rate():
    assert run("i/PRON my/PRON me/PRON dog/NOUN run/VERB am/AUX we/PRON the/DET big/ADJ fast/ADV")["i_rate"]["value"] == 0.3


def test_fixture_we_rate():
    assert run("we/PRON our/PRON us/PRON i/PRON dog/NOUN run/VERB am/AUX the/DET big/ADJ fast/ADV")["we_rate"]["value"] == 0.3


def test_fixture_you_rate():
    r = run("you/PRON your/PRON yourself/PRON i/PRON dog/NOUN run/VERB the/DET big/ADJ fast/ADV and/CCONJ")
    assert r["you_rate"]["value"] == 0.3 and r["you_rate"]["den"] == 10


def test_fixture_pronoun_rate():
    r = run(TEN)  # i we you they = 4 of 10
    assert r["pronoun_rate"]["value"] == 0.4 and r["pronoun_rate"]["num"] == 4


def test_fixture_article_rate():
    assert run(TEN)["article_rate"]["value"] == 0.2


def test_fixture_preposition_rate():
    assert run(TEN)["preposition_rate"]["value"] == 0.1


def test_fixture_auxiliary_rate():
    # words: i am going to do it  -> 6 words; aux am, do = 2 of 6 ; clitic 'll adds one aux but no word
    r = run("i/PRON am/AUX going/VERB to/PART do/AUX it/PRON")
    assert r["auxiliary_rate"]["num"] == 2 and r["auxiliary_rate"]["den"] == 6
    r = run("i/PRON 'll/AUX go/VERB and/CCONJ it/PRON 's/AUX fine/ADJ")  # 'll and 's(AUX): 2 aux over 5 words
    assert r["auxiliary_rate"]["num"] == 2 and r["auxiliary_rate"]["den"] == 5
    r = run("i/PRON do/AUX n't/PART go/VERB the/DET dog/NOUN 's/PART ball/NOUN")  # possessive 's not aux
    assert r["auxiliary_rate"]["num"] == 1


def test_fixture_negation_rate():
    # not, n't, never, nothing = 4 over 8 words (n't is not a word): do n't not never nothing x x x
    r = run("do/AUX n't/PART go/VERB not/PART never/ADV nothing/PRON dog/NOUN run/VERB")
    assert r["negation_rate"]["num"] == 4 and r["negation_rate"]["den"] == 7
    r = run("ca/AUX n't/PART go/VERB")  # stub 'ca' counts as aux because n't follows
    assert r["auxiliary_rate"]["num"] == 1 and r["negation_rate"]["num"] == 1


def test_fixture_conjunction_rate():
    r = run("and/CCONJ but/CCONJ because/SCONJ if/SCONJ dog/NOUN run/VERB big/ADJ fast/ADV the/DET a/DET")
    assert r["conjunction_rate"]["value"] == 0.4


def test_fixture_noun_rate():
    assert run("dog/NOUN dog/NOUN run/VERB big/ADJ fast/ADV the/DET a/DET of/ADP and/CCONJ i/PRON")["noun_rate"]["value"] == 0.2


def test_fixture_verb_rate():
    assert run("dog/NOUN run/VERB run/VERB am/AUX big/ADJ fast/ADV the/DET a/DET of/ADP i/PRON")["verb_rate"]["value"] == 0.2


def test_fixture_adjective_rate():
    assert run("dog/NOUN run/VERB big/ADJ big/ADJ big/ADJ fast/ADV the/DET a/DET of/ADP i/PRON")["adjective_rate"]["value"] == 0.3


def test_fixture_adverb_rate():
    assert run("dog/NOUN run/VERB big/ADJ fast/ADV fast/ADV the/DET a/DET of/ADP and/CCONJ i/PRON")["adverb_rate"]["value"] == 0.2


def test_fixture_mattr50():
    seq = " ".join(f"w{i % 25}/NOUN" for i in range(60))      # 25 types repeating, 60 tokens, 11 windows
    # each 50-window holds all 25 types: TTR = 25/50 = 0.5
    assert abs(run(seq)["mattr50"]["value"] - 0.5) < 1e-12 and run(seq)["mattr50"]["den"] == 11
    assert not run(" ".join(f"w{i}/NOUN" for i in range(49)))["mattr50"]["valid"]
    assert run(" ".join(f"w{i}/NOUN" for i in range(50)))["mattr50"]["value"] == 1.0


def test_fixture_log_word_freq():
    # content words dog 5, run 4, big 6, fast 3 -> mean 4.5; 'the' and unknown word 'zzz' (zipf 0) are skipped
    r = run("dog/NOUN run/VERB big/ADJ fast/ADV the/DET zzz/NOUN")
    assert r["log_word_freq"]["value"] == 4.5 and r["log_word_freq"]["den"] == 4


def test_fixture_speech_rate():
    # 120 word tokens over 45 s of own turns = 160 words per minute
    r = run(" ".join(["dog/NOUN"] * 120), speak_s=45.0)
    assert abs(r["speech_rate"]["value"] - 160.0) < 1e-9
    assert not run("dog/NOUN", speak_s=0.0)["speech_rate"]["valid"]


def test_fixture_filler_rate():
    # um, uh, umm among 17 other eligible words + 3 fillers: 1000 * 3 / 20 = 150 ; placeholder not in the denominator
    spec = "um/INTJ uh/INTJ umm/INTJ " + " ".join(["dog/NOUN"] * 17) + " xxpersonxx/PROPN"
    r = run(spec)
    assert r["filler_rate"]["value"] == 150.0 and r["filler_rate"]["den"] == 20


def test_fixture_um_ratio():
    r = run("um/INTJ umm/INTJ uh/INTJ dog/NOUN run/VERB")
    assert abs(r["um_ratio"]["value"] - 2 / 3) < 1e-12 and r["um_ratio"]["den"] == 3
    z = run("dog/NOUN run/VERB")["um_ratio"]
    assert not z["valid"] and z["num"] == 0 and z["den"] == 0 and z["reason"] == "zero_fillers"


def test_fixture_mean_turn_length():
    assert run(" ".join(["dog/NOUN"] * 30), n_turns=4)["mean_turn_length"]["value"] == 7.5
    assert not run("dog/NOUN", n_turns=0)["mean_turn_length"]["valid"]


def test_fixture_speaking_share():
    assert run("dog/NOUN", own=300, partner=700)["speaking_share"]["value"] == 0.3
    assert not run("dog/NOUN", own=0, partner=0)["speaking_share"]["valid"]


def test_fixture_backchannel_rate():
    assert run("dog/NOUN", partner=500, bc=25)["backchannel_rate"]["value"] == 5.0
    assert not run("dog/NOUN", partner=0, bc=3)["backchannel_rate"]["valid"]


# ---------------- shared rules
def test_placeholders_and_fillers_excluded_from_denominators():
    a = run("i/PRON dog/NOUN run/VERB big/ADJ")
    b = run("i/PRON xxpersonxx/PROPN dog/NOUN um/INTJ run/VERB xxorgxx/PROPN big/ADJ uh/INTJ")
    for f in ("i_rate", "noun_rate", "verb_rate", "adjective_rate", "mattr50"):
        assert a[f]["value"] == b[f]["value"] and a[f]["den"] == b[f]["den"], f


def test_clitic_with_ineligible_host_not_counted():
    r = run("xxpersonxx/PROPN 's/AUX here/ADV dog/NOUN")
    assert r["auxiliary_rate"]["num"] == 0 and r["auxiliary_rate"]["den"] == 2


def test_short_text_invalid_and_zero_denominator():
    r = run("i/PRON dog/NOUN", min_eligible=5)
    assert not r["i_rate"]["valid"] and r["i_rate"]["reason"] == "too_few_eligible_words"
    r = run("um/INTJ xxpersonxx/PROPN")
    assert r["i_rate"]["reason"] == "zero_denominator" and not r["mattr50"]["valid"]


def test_word_lists_do_not_overlap_across_function_families():
    assert not (F.PREPOSITIONS & F.CONJUNCTIONS) and not (F.ARTICLES & F.PREPOSITIONS)
    assert not (F.I_WORDS & F.WE_WORDS) and not (F.WE_WORDS & F.YOU_WORDS) and not (F.I_WORDS & F.YOU_WORDS)
    assert not (F.AUXILIARIES & F.NEGATIONS)


def test_feature_list_has_21_and_ranges_cover_all():
    assert len(F.FEATURES) == 21 and len(set(F.FEATURES)) == 21 and set(F.RANGES) == set(F.FEATURES)


def test_placeholder_swap_roundtrip_and_spacy_integration():
    spacy = pytest.importorskip("spacy")
    nlp = spacy.load("en_core_web_sm", disable=["parser", "ner", "lemmatizer"])
    text = F.swap_placeholders("Um, I don't know [PERSON], we're not sure uh.")
    ts = F.tokenize(nlp(text))
    assert [t.ph for t in ts if t.ph] == ["PERSON"]
    assert sum(1 for t in ts if t.filler == "um") == 1 and sum(1 for t in ts if t.filler == "uh") == 1
    r = F.session_features(ts, 1, 10.0, 10, 10, 0, min_eligible=1)
    assert r["negation_rate"]["num"] == 2          # n't and not
    assert r["i_rate"]["num"] == 1 and r["we_rate"]["num"] == 1
    assert r["auxiliary_rate"]["num"] >= 2         # do (don't), 're
