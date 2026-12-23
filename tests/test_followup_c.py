"""Follow-up C (redundancy of the features): invented data with a known structure."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import followup_c as fc  # noqa: E402
def _data(n=600, seed=3):
    r = np.random.default_rng(seed)
    f1, f2 = r.standard_normal(n), r.standard_normal(n)
    X = np.c_[f1 + 0.3 * r.standard_normal(n), f1 + 0.3 * r.standard_normal(n), f2 + 0.3 * r.standard_normal(n), f2 + 0.3 * r.standard_normal(n), r.standard_normal(n)]
    return X
def test_unique_share_independent_and_copy():
    r = np.random.default_rng(1)
    A = r.standard_normal((2000, 3))
    assert np.all(fc.unique_share(A) > 0.98)
    B = np.c_[A, A[:, 0] + 0.01 * r.standard_normal(2000)]
    u = fc.unique_share(B)
    assert u[0] < 0.01 and u[3] < 0.01 and u[1] > 0.98
def test_parallel_analysis_and_loadings_recover_two_factors():
    X = _data()
    Z = (X - X.mean(0)) / X.std(0, ddof=1)
    R = fc.corr(Z)
    ev, thr, k = fc.parallel_analysis(R, Z.shape[0], 200, np.random.SeedSequence([1]))
    assert k == 2
    L, h = fc.factor_loadings(R, k)
    assert abs(L[0, 0]) > 0.8 and abs(L[1, 0]) > 0.8 and abs(L[2, 1]) > 0.8 and abs(L[3, 1]) > 0.8
    assert abs(L[4]).max() < 0.2
def test_rule_flags_copy_only():
    feats = ["i_rate", "we_rate", "you_rate"]
    r = np.random.default_rng(2)
    a = r.standard_normal(500)
    X = np.c_[a, a + 0.05 * r.standard_normal(500), r.standard_normal(500)]
    out = fc.analyse(X, feats, "candor", 50, np.random.SeedSequence([1]), {"i_rate": 0.3, "we_rate": 0.2, "you_rate": 0.4})
    fl = {x["feature"]: x for x in out["rows_f"]}
    assert fl["i_rate"]["flagged_future"] and fl["we_rate"]["flagged_future"] and not fl["you_rate"]["flagged_future"]
    assert fl["i_rate"]["kept_for_future_studies"] and not fl["we_rate"]["kept_for_future_studies"]
