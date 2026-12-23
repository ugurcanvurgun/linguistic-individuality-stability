"""Window builder on tiny synthetic transcripts (spaCy small model; invented text, no real data)."""
import inspect
import re
import sys
from pathlib import Path
import pytest
SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))
sys.path.insert(0, str(SRC / "candor"))
import build_windows as bw  # noqa: E402
import e2e_features as ef  # noqa: E402
VOCAB = ("we went out and then it was really good to see the people there so I think you know that we could do more of this "
         "because they said that nothing is going to change but maybe it will").split()
def text(n, start=0):
    return " ".join(VOCAB[(start + i) % len(VOCAB)] for i in range(n))
@pytest.fixture(scope="module", autouse=True)
def nlp():
    bw.init_worker()
ASSENT = sorted(bw.main_cfg()["assent_words"])
def task(model="naturalturn", n_own=1100, with_propn=False, extra=""):
    own = [(extra + text(n_own // 2), 0.0, 400.0), (text(n_own - n_own // 2, 7) + (" John Smith visited Paris." if with_propn else ""), 420.0, 900.0)]
    return dict(key=("P1", "C1", "P2", 4), model=model, assent=ASSENT, own_parts=own, channel=None)
def test_window_counts_exact_for_all_sizes_and_columns():
    t = task()
    rows, err = bw.candor_task(t)
    assert err is None
    kept = len(ef.tag_parts(bw._nlp, t["own_parts"]))
    for n in (250, 500, 1000):
        r = [x for x in rows if x["size"] == n]
        assert len(r) == kept // n
        assert [x["pos"] for x in r] == list(range(1, len(r) + 1)) and [x["k"] for x in r] == list(range(len(r)))
    assert {x["size"] for x in rows} == {250, 500, 1000}
    assert all(f in rows[0] for f in ("speech_rate", "assent_rate", "i_rate", "filler_rate", "um_ratio"))
def test_minute_tags_increase_within_each_size():
    rows, _ = bw.candor_task(task())
    for n in (250, 500, 1000):
        m = [x["minute"] for x in rows if x["size"] == n]
        assert m == sorted(m) and len(set(m)) == len(m)
def test_propn_excluded_from_stream_and_windows():
    plain = ef.tag_parts(bw._nlp, [("we met John Smith in Paris and then went home", 0.0, 10.0)])
    words = [w[0][0] for w in plain]
    assert "john" not in words and "smith" not in words and "paris" not in words
    assert "went" in words and "home" in words
    a, _ = bw.candor_task(task(with_propn=False))
    b, _ = bw.candor_task(task(with_propn=True))
    assert len([x for x in a if x["size"] == 250]) == len([x for x in b if x["size"] == 250])
def test_audiophile_has_15_features_without_speech_rate():
    rows, err = bw.candor_task(task(model="audiophile"))
    assert err is None and rows
    feats = {k for k in rows[0] if not (k.endswith("__num") or k.endswith("__den"))}
    assert "speech_rate" not in feats and "backchannel_rate" not in feats
    assert {"filler_rate", "um_ratio", "assent_rate"} <= feats
    assert len([f for f in feats if f in ef.CANDOR_FEATURES + ["assent_rate"]]) == 15
def test_sporc_task_has_12_text_features_and_all_sizes():
    t = dict(host="H1", episode="E1", etype="solo", day=3, week=1, parts=[(text(1200), 0.0, 900.0)])
    rows, err = bw.sporc_task(t)
    assert err is None
    assert {x["size"] for x in rows} == {250, 500, 1000}
    assert "filler_rate" not in rows[0] and "assent_rate" not in rows[0] and all(f in rows[0] for f in ef.SPORC_FEATURES)
    assert [x["pos"] for x in rows if x["size"] == 500] == [1, 2]
def test_assent_word_list_is_fixed_open_list_in_config():
    assert ASSENT == sorted(["yes", "yeah", "yea", "yep", "yup", "okay", "ok", "agree", "agreed", "alright"])
def test_assent_row_per_100_stretch_words():
    words = [(w, "X", ()) for w in ["yeah", "okay", "the", "ok"] + ["dog"] * 96]
    r = bw.assent_row(words, 100, frozenset(ASSENT))
    assert r["valid"] and r["value"] == pytest.approx(3.0) and (r["num"], r["den"]) == (3, 100)
    assert bw.assent_row([("dog", "X", ())] * 10, 10, frozenset(ASSENT))["value"] == 0.0
def test_assent_tokenisation_case_punctuation_and_multiword_forms():
    toks = ef.tag_parts(bw._nlp, [("Yeah, OK. Okay! I agree, all right, yes... mm-hmm, uh-huh, y'all", 0.0, 10.0)])
    low = [w[0][0] for w in toks]
    assert sum(w in ASSENT for w in low) == 5            # yeah, ok, okay, agree, yes; "all right", "mm-hmm" and "uh-huh" are not matched
def test_assent_counted_in_window_rows_and_not_from_backchannel_pieces():
    rows, _ = bw.candor_task(task(extra="yeah okay yes "))
    last = [x for x in rows if x["size"] == 250][-1]
    assert "backchannel_rate" not in last and last["assent_rate__den"] == 250
    assert last["assent_rate"] == pytest.approx(100.0 * last["assent_rate__num"] / 250)
    assert sum(x["assent_rate__num"] for x in rows if x["size"] == 250) >= 3
def test_survey_allowlist_static():
    import run_step2 as s2
    assert bw.SURVEY_COLUMNS == ["conversation_id", "user_id", "date"]
    assert 'columns=["conversation_id", "user_id", "date"]' in inspect.getsource(s2.load)
    src = inspect.getsource(bw)
    assert not re.search(r"survey\.parquet|read_parquet\([^)]*survey", src)          # survey is read only through run_step2.load
    assert "main_cohort" not in src or "--cohort main" in src                         # main is never built by default
def test_main_cohort_is_not_run_by_tests_or_default():
    import argparse
    src = inspect.getsource(bw.main)
    assert 'required=True' in src and 'default="main"' not in src
