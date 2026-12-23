"""Follow-up 12e F (assent words in SPoRC): invented words with a known number of assent words; the word list is the configured one."""
import sys
from pathlib import Path
import numpy as np
import pytest
SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))
sys.path.insert(0, str(SRC / "candor"))
import build_windows as bw  # noqa: E402
import e2e_features as ef  # noqa: E402
import followup_assent_sporc as fa  # noqa: E402
ASSENT = frozenset(bw.main_cfg()["assent_words"])
META = dict(host="H1", episode="E1", etype="solo", day=3, week=1)
def rec(w, pos="NOUN"):
    return (w, pos, ())
def stream(n, assent_at=(), fillers_at=()):
    """n invented word records (time 0.5 s apart); assent words at the given indices, filler tokens at the others given."""
    out = []
    for i in range(n):
        w = "yeah" if i in assent_at else ("um" if i in fillers_at else f"thing{i % 7}")
        out.append((rec(w), 0.5 * i))
    return out
def test_word_list_is_the_configured_one_and_is_not_widened():
    assert ASSENT == set(["yes", "yeah", "yea", "yep", "yup", "okay", "ok", "agree", "agreed", "alright"])
    assert not {"right", "mm", "sure", "um"} & ASSENT
def test_assent_rate_is_known_number_per_100_words_at_every_size():
    at = {3, 40, 90, 200, 260, 499, 501, 700}                       # 8 invented assent words in the first 1,000 words
    rows = fa.windows_from_stream(stream(1000, assent_at=at), META, ASSENT)
    for n in (250, 500, 1000):
        r = [x for x in rows if x["size"] == n]
        assert len(r) == 1000 // n
        for k, x in enumerate(r):
            known = sum(1 for i in at if k * n <= i < (k + 1) * n)
            assert x["assent_rate__num"] == known and x["assent_rate__den"] == n
            assert x["assent_rate"] == pytest.approx(100.0 * known / n)
    assert sum(x["assent_rate__num"] for x in rows if x["size"] == 250) == 8
def test_other_words_and_the_other_features_are_the_same_as_without_the_new_feature():
    s = stream(500, assent_at={1, 2, 3})
    rows = fa.windows_from_stream(s, META, ASSENT)
    plain = ef.window_features(ef.cut_windows(s, 500)[0]["words"], 500, with_fillers=False)
    x = [r for r in rows if r["size"] == 500][0]
    for f in plain:
        assert x[f] == plain[f]["value"] and x[f + "__num"] == plain[f]["num"]
    assert [x[k] for k in ("host", "episode", "etype", "day", "week", "size", "k", "pos")] == ["H1", "E1", "solo", 3, 1, 500, 0, 1]
    assert "filler_rate" not in x and "um_ratio" not in x         # fillers and um ratio are not added to SPoRC
def test_unlisted_words_and_the_empty_stream_give_zero_or_nothing():
    s = [(rec(w), 0.5 * i) for i, w in enumerate((["right", "mm", "sure", "yes"] * 125))]
    x = [r for r in fa.windows_from_stream(s, META, ASSENT) if r["size"] == 500][0]
    assert x["assent_rate__num"] == 125 and x["assent_rate"] == pytest.approx(25.0)
    assert fa.windows_from_stream([], META, ASSENT) == []
def test_counts_and_rates_known_numbers():
    s = stream(400, assent_at={0, 1, 2, 3}, fillers_at={10, 11, 12, 13, 14, 15, 16, 17})
    assert fa.stream_counts(s, ASSENT) == (400, 4, 8)
    a, f = fa.rates(400, 4, 8)
    assert a == pytest.approx(1.0) and f == pytest.approx(20.0)
    toks = [(rec(w), 0.0) for w in ("um", "uh", "umm", "uhh", "er", "erm", "hmm", "mm", "ummm")]
    assert fa.stream_counts(toks, ASSENT)[2] == 7                 # the seven listed tokens only
    assert np.isnan(fa.rates(0, 0, 0)[0])
def test_check_row_pools_words_and_summarises_people():
    per = {"A": np.array([1000.0, 10, 2]), "B": np.array([3000.0, 6, 0]), "C": np.array([0.0, 0, 0])}
    r = fa.check_row("sporc", "invented", per, "episodes", 5)
    assert r["words"] == 4000 and r["people"] == 2 and r["episodes"] == 5
    assert r["assent_per_100_words"] == pytest.approx(0.4) and r["filler_per_1000_words"] == pytest.approx(0.5)
    assert r["assent_per_100_words_median_person"] == pytest.approx((1.0 + 0.2) / 2)
def test_task_on_invented_text_counts_assent_words_with_spacy():
    bw.init_worker()
    filler = " ".join(["we went out and then it was really good to see the people there"] * 40)
    text = filler + " yeah okay yes " + filler
    t = dict(host="H", episode="E", etype="solo", day=1, week=1, parts=[(text, 0.0, 600.0)], assent=sorted(ASSENT))
    rows, counts, err = fa.sporc_task(t)
    assert err is None
    assert counts[1] == 3 and counts[0] > 500
    assert sum(r["assent_rate__num"] for r in rows if r["size"] == 250) == 3
