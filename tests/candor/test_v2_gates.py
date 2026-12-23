import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src" / "candor"))
import run_v2_gates as g  # noqa: E402


def test_merged_time():
    assert g.merged_time([(0, 1), (1.5, 2)]) == 2.0
    assert g.merged_time([(0, 1), (3, 4)]) == 2.0
    assert g.merged_time([]) == 0.0


def test_window_tags_exact_counts_and_order():
    parts = [([True] * 300, 0.0, 60.0), ([True] * 300, 70.0, 130.0)]
    tg = g.window_tags(parts)
    assert len(tg) == 2
    assert tg == sorted(tg) and tg[0] < tg[1]
    assert abs(tg[0] - (125.5 / 300 * 60) / 60) < 1e-9


def test_window_tags_skip_propn():
    parts = [([True, False] * 250, 0.0, 100.0)]
    assert len(g.window_tags(parts)) == 1


def test_bins():
    c = g.bin_counts([("a", 0.5), ("b", 1.0), ("a", 3.5)])
    assert c == {0: 2, 1: 1}
    assert g.last_bin_used({0: 60, 1: 55, 2: 10}) == 1
    assert g.last_bin_used({0: 10}) is None
