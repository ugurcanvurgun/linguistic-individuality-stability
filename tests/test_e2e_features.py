"""Tests for src/e2e_features.py (R7 end-to-end window features: no redaction, PROPN excluded)."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import e2e_features as ef  # noqa: E402
class T:  # minimal spaCy token stand-in
    def __init__(self, text, pos):
        self.text, self.pos_ = text, pos
        self.is_space = False
        self.is_punct = not any(c.isalnum() for c in text)
def toks(spec):
    return [T(*s.split("/")) for s in spec.split()]
def zipf(w):
    return 5.0
def test_propn_dropped_with_clitic_and_not_counted():
    words, pos, m = ef.tag_turn(toks("i/PRON saw/VERB anna/PROPN 's/PART dog/NOUN do/AUX n't/PART go/VERB"))
    assert [w[0] for w in words] == ["i", "saw", "dog", "do", "go"]
    assert m == 6 and pos == [0, 1, 3, 4, 5]
    assert words[3][2] == (("n't", "PART"),) and words[2][2] == ()   # the 's of the dropped name is dropped
def test_window_features_counts_and_denominators():
    spec = "i/PRON think/VERB we/PRON do/AUX n't/PART go/VERB to/ADP the/DET park/NOUN um/INTJ uh/INTJ really/ADV and/CCONJ you/PRON know/VERB"
    words, _, _ = ef.tag_turn(toks(spec))
    assert len(words) == 14
    r = ef.window_features(words, 14, zipf=zipf)
    assert r["i_rate"]["den"] == 12 and r["i_rate"]["num"] == 1          # fillers are not eligible words
    assert r["we_rate"]["num"] == 1 and r["you_rate"]["num"] == 1 and r["pronoun_rate"]["num"] == 3
    assert r["negation_rate"]["num"] == 1 and r["auxiliary_rate"]["num"] == 1   # do + n't
    assert r["preposition_rate"]["num"] == 1 and r["conjunction_rate"]["num"] == 1 and r["adverb_rate"]["num"] == 1
    assert r["noun_rate"]["num"] == 1 and r["verb_rate"]["num"] == 3
    assert r["filler_rate"]["num"] == 2 and abs(r["filler_rate"]["value"] - 1000 * 2 / 12) < 1e-9
    assert r["um_ratio"]["value"] == 0.5 and r["log_word_freq"]["value"] == 5.0
def test_invalid_without_imputation():
    words, _, _ = ef.tag_turn(toks("um/INTJ uh/INTJ um/INTJ dog/NOUN"))
    r = ef.window_features(words, 4, zipf=zipf)
    assert not r["i_rate"]["valid"] and r["i_rate"]["value"] is None and r["i_rate"]["reason"] == "too_few_eligible_words"
    words, _, _ = ef.tag_turn(toks("dog/NOUN cat/NOUN dog/NOUN cat/NOUN"))
    assert not ef.window_features(words, 4, zipf=zipf)["um_ratio"]["valid"]      # zero fillers: numerator and denominator kept
    assert ef.window_features(words, 4, zipf=zipf)["um_ratio"]["den"] == 0
def test_cut_windows_exact_size_and_increasing_tags():
    stream = [((f"w{i}", "NOUN", ()), 1.0 + i) for i in range(23)]
    w = ef.cut_windows(stream, 10)
    assert len(w) == 2 and all(len(x["words"]) == 10 for x in w)
    assert w[0]["t_next"] == w[1]["t_first"] and w[0]["tag_min"] < w[1]["tag_min"]
    assert np.isclose(w[0]["tag_min"], stream[5][1] / 60.0)
