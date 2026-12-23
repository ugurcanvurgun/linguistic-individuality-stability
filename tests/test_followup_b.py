"""Follow-up B (invented data only): the per-bin check summary marks a planted answer as recovered or not."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import followup_b as fb  # noqa: E402
def _fake(si, vp, vq, vs, ve, lo, hi):
    return si, [dict(bin=0, vp=vp, vq=vq, vs=vs, ve=ve, share_p=vp / (vp + vq + vs + ve), conv=True, lo=lo, hi=hi) for _ in range(5)]
def test_summarise_pass_and_fail():
    ok = [_fake(0, 0.4, 0.1, 0.2, 0.3, 0.3, 0.5), _fake(1, 0.5, 0.0, 0.2, 0.3, 0.4, 0.6), _fake(2, 0.3, 0.3, 0.2, 0.2, 0.2, 0.4)]
    assert all(r["result"] == "PASS" for r in fb.summarise(ok, 5, 1))
    bad = [_fake(0, 0.4, 0.1, 0.2, 0.45, 0.3, 0.5), _fake(1, 0.5, 0.0, 0.2, 0.3, 0.4, 0.6), _fake(2, 0.3, 0.3, 0.2, 0.2, 0.2, 0.4)]
    r = fb.summarise(bad, 5, 1)
    assert r[0]["result"] == "FAIL" and r[0]["residual_ok"] is False
def test_simulate_shape_on_tiny_layout():
    W = dict(n_people=3, n_calls=4, person=np.array([0, 0, 1, 2]), call=np.array([0, 1, 2, 3]), partner=np.array([1, 0, 0, 0]))
    y = fb.simulate(np.random.default_rng(1), W, 0.4, 0.1, 0.2, 0.3)
    assert y.shape == (4,)
