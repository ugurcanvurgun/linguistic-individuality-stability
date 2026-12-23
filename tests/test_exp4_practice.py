import sys
from pathlib import Path
import numpy as np
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import exp4_practice as e


def calls(P=120, rng=None):
    rng = rng or np.random.default_rng(0)
    k = rng.integers(2, 8, P)
    person = np.repeat(np.arange(P), k)
    day = np.concatenate([np.sort(rng.integers(0, 300, n)) for n in k])
    partner = rng.integers(1000, 1000 + P * 2, person.size)
    return e.build_calls(person, partner, np.arange(person.size), day, np.full(person.size, 8))


def test_build_calls_filters_ranks_and_caps():
    person = np.array([0, 0, 0, 1, 1, 2, 2, 2, 2, 2, 2, 2])
    day = np.array([10, 40, 20, 5, 6, 1, 2, 3, 4, 5, 6, 7])
    D = e.build_calls(person, np.arange(12), np.arange(12), day, np.ones(12))
    assert D["n_people"] == 2 and D["person"].size == 10          # person 1 has only 2 calls
    assert D["convn"].tolist() == [1, 2, 3, 1, 2, 3, 4, 5, 5, 5]
    assert D["gap"][1] == 10 and D["gap"][2] == 20                 # sorted by day: 10, 20, 40
    assert D["gap"][0] == pytest.approx(15)                        # first call takes the person's mean gap
    assert D["ncalls"].tolist() == [3, 3, 3] + [7] * 7


def test_ols_cluster_matches_statsmodels():
    import statsmodels.api as sm
    rng = np.random.default_rng(1)
    g = np.repeat(np.arange(60), 5)
    X = np.column_stack([np.ones(300), rng.normal(size=300)])
    y = X @ [1, .5] + rng.normal(size=60)[g] + rng.normal(size=300)
    b, s = e.ols_cluster(X, y, g)
    r = sm.OLS(y, X).fit(cov_type="cluster", cov_kwds={"groups": g}, use_correction=True)
    assert b == pytest.approx(r.params) and s == pytest.approx(r.bse, rel=0.02)


def test_planted_change_detected_and_absent_change_not():
    D = calls(300, np.random.default_rng(2))
    hits, false = 0, 0
    for r in range(20):
        rng = np.random.default_rng(100 + r)
        y1 = e.simulate_values(rng, D, 0.15, 0.0)
        y0 = e.simulate_values(rng, D, 0.0, 0.0)
        b, s = e.fit_fast(D, y1)
        hits += abs(b / s) > 1.96
        b, s = e.fit_fast(D, y0)
        false += abs(b / s) > 1.96
    assert hits >= 18 and false <= 4


def test_total_calls_covariate_removes_attrition_bias():
    D = calls(400, np.random.default_rng(3))
    z_with, z_without = [], []
    for r in range(15):
        y = e.simulate_values(np.random.default_rng(r), D, 0.0, 0.4)
        b, s = e.fit_fast(D, y)
        z_with.append(abs(b / s))
        b, s = e.fit_fast(D, y, use_ncalls=False)
        z_without.append(abs(b / s))
    assert np.mean(np.array(z_with) > 1.96) <= 0.25
    assert np.mean(np.array(z_without) > 1.96) >= 0.5


def test_full_model_agrees_with_fast_estimator():
    D = calls(80, np.random.default_rng(4))
    y = e.simulate_values(np.random.default_rng(5), D, 0.1, 0.0)
    bf, sf = e.fit_full(D, y)
    ba, sa = e.fit_fast(D, y)
    assert bf == pytest.approx(ba, abs=0.05)


def test_early_selfmatch_interaction_is_recovered():
    rng = np.random.default_rng(6)
    n = 4000
    person = rng.integers(0, 300, n)
    own = rng.normal(size=n)
    convn = rng.integers(1, 6, n).astype(float)
    y = (0.2 + 0.1 * convn) * own + rng.normal(0, 0.5, n)
    minute = rng.uniform(0, 12, n)
    b, s = e.early_selfmatch_by_conv(own, y, convn, minute, person)
    assert b == pytest.approx(0.1, abs=0.04) and b / s > 3
