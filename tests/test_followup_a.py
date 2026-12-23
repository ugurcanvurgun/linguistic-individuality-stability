"""Follow-up A (invented data only): spline basis, built-in weights, true word counts."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import followup_a as fa  # noqa: E402
def test_ns_basis_linear_beyond_boundaries_and_shape():
    kn = np.array([50., 150., 350., 850., 1750., 12450.])
    B = fa.ns_basis(np.array([20000., 30000., 40000.]), kn)
    assert B.shape == (3, 6)
    assert np.allclose(np.diff(B[:, 2:], 2, axis=0), 0, atol=1e-6)      # nonlinear terms are linear beyond the last knot
def test_weights_and_true_words():
    assert np.allclose(fa.weight_a(11, 0.0), 1)
    a = fa.weight_a(11, 0.2)
    assert np.isclose(a[0], 0.8) and np.allclose(a[4:], 1) and np.all(np.diff(a) >= 0)
    assert np.isclose(fa.d_true(300, 0.1), 300 * 0.8 / 0.9)
    assert fa.d_true(300, 0.9) == 0.0
