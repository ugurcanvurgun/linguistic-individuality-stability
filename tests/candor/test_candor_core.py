import os
import stat
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src" / "candor"))
import core  # noqa: E402


def test_tokens_and_fillers():
    n, f = core.count_own_and_fillers("Um, I <<think>> uh... it's fine, uhm yes")
    assert n == 8 and f == 3
    assert core.filler_rate(5, 1000) == 5.0
    assert core.count_own_and_fillers("") == (0, 0)


def mk(n, dur=5.0, big_first=None, big_last=None):
    t = [(i, i * 10.0, i * 10.0 + dur) for i in range(n)]
    if big_first:
        t[0] = (0, 0.0, big_first)
    if big_last:
        t[-1] = (n - 1, (n - 1) * 10.0, (n - 1) * 10.0 + big_last)
    return t


def test_trim_annotation_bounds():
    d = core.trim_decision(mk(10), 25.0, 70.0)
    assert d["dropped"] == {0, 1, 2, 7, 8, 9}
    assert d["applies"] and d["ann_start"] and d["ann_end"]


def test_trim_unusable_annotation_falls_back():
    d = core.trim_decision(mk(10, big_first=300.0), -5.0, 9999.0)
    assert d["dropped"] == {0}
    assert not d["ann_start"] and not d["ann_end"] and d["applies"]


def test_trim_fallback_last_and_not_evaluable():
    assert core.trim_decision(mk(10, big_last=200.0), None, None)["dropped"] == {9}
    d = core.trim_decision(mk(2, big_first=500.0), None, None)
    assert d["dropped"] == set() and not d["applies"]
    assert core.trim_decision(mk(10), float("nan"), float("nan"))["dropped"] == set()


def test_keys_unique_stable_and_private_file(tmp_path):
    k = core.new_keys(["a", "b", "c"], "P")
    assert len(set(k.values())) == 3 and all(v.startswith("P") for v in k.values())
    k2 = core.new_keys(["a", "b", "c", "d"], "P", k)
    assert all(k2[x] == k[x] for x in k) and len(set(k2.values())) == 4
    p = tmp_path / "x" / "key_map.csv"
    core.write_private(str(p), "a")
    assert stat.S_IMODE(os.stat(p).st_mode) == 0o600


def test_cohort_draw_is_seeded_and_sized():
    keys = [f"P{i:04d}" for i in range(300)]
    a, b = core.draw_cohort(keys), core.draw_cohort(reversed(keys))
    assert a == b and len(a) == 50 and len(set(a)) == 50
    assert core.draw_cohort(keys[:10]) == sorted(keys[:10])


def test_regex_redaction_placeholders():
    t, c = core.redact("mail me at jo.doe@example.com or call 555-123-4567 see https://example.org/x ok")
    assert t == "mail me at [EMAIL] or call [PHONE] see [URL] ok"
    assert c == {"EMAIL": 1, "PHONE": 1, "URL": 1}


def test_ner_redaction_with_model():
    spacy = pytest.importorskip("spacy")
    try:
        nlp = spacy.load("en_core_web_sm")
    except OSError:
        pytest.skip("model missing")
    t, c = core.redact("Yesterday Barack Obama flew from Paris to Chicago.", nlp)
    assert "Obama" not in t and "[PERSON]" in t and "[GPE]" in t
