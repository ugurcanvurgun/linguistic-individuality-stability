"""Follow-up D (invented numbers only): 15-second speaking pieces, summary of a curve, family mean."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import followup_d as fd  # noqa: E402
def test_speech_pieces_cut_at_fifteen_seconds_and_drop_the_rest():
    words = [(i * 0.5, i * 0.5 + 0.4) for i in range(100)]          # one block (gaps 0.1 s are bridged): 49.9 s of speech
    p = fd.speech_pieces(words)
    assert len(p) == 3 and abs(p[0][0] - 7.5) < 0.5 and p[1][0] > p[0][0]
    assert all(100 < rate < 130 for _, rate in p)                   # 2 words per second
def test_speech_pieces_do_not_count_long_pauses():
    words = [(0.0, 10.0), (50.0, 56.0)]                              # 10 s, a 40 s pause, 6 s: 16 s of speech in total
    p = fd.speech_pieces(words)
    assert len(p) == 1 and abs(p[0][0] - 8.0) < 1e-9
def test_summarize_first_position_and_undefined():
    c = np.minimum(1.0, fd.GRID / 500.0)
    later, w, at1 = fd.summarize(c, 50.0)
    assert np.isclose(later, 1.0) and w == 450.0 and not at1
    later, w, at1 = fd.summarize(np.ones(fd.GRID.size), 50.0)
    assert w == 50.0 and at1
    later, w, at1 = fd.summarize(-np.ones(fd.GRID.size), 50.0)
    assert np.isnan(w) and not at1
def test_family_curve_is_the_mean():
    cur = fd.family_curve({"a": np.zeros(3), "b": np.ones(3) * 2}, ["a", "b"])
    assert np.allclose(cur, 1.0)
def test_knots_distinct_and_unchanged_for_short_stretches():
    pos100 = np.concatenate([100.0 * (np.arange(n) + 0.5) for n in [25] * 400])
    k = fd.knots(pos100, 100)
    assert np.all(np.diff(k) > 0) and k[0] == 50.0
    assert np.allclose(k[1:5], np.quantile(pos100, [0.05, 0.15, 0.35, 0.65]))
    pos250 = np.concatenate([250.0 * (np.arange(n) + 0.5) for n in [10] * 400])
    k = fd.knots(pos250, 250)
    assert np.all(np.diff(k) >= 250 - 1e-9) and k[0] == 125.0
