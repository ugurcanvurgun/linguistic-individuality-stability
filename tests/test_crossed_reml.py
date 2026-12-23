import sys
from pathlib import Path
import numpy as np
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import crossed_reml as cr


def data(seed=0, n=400):
    rng = np.random.default_rng(seed)
    p, q, c = rng.integers(0, 60, n), rng.integers(0, 70, n), rng.integers(0, 90, n)
    x = rng.normal(size=n)
    y = 1 + 0.5 * x + rng.normal(0, .8, 60)[p] + rng.normal(0, .4, 70)[q] + rng.normal(0, .5, 90)[c] + rng.normal(0, 1, n)
    return x, y, p, q, c


def test_matches_statsmodels_crossed_reml():
    import pandas as pd
    import statsmodels.formula.api as smf
    x, y, p, q, c = data()
    f = cr.Crossed(np.column_stack([np.ones(x.size), x]), [p, q, c]).fit(y)
    df = pd.DataFrame(dict(y=y, x=x, p=p, q=q, c=c, g=1))
    r = smf.mixedlm("y ~ x", df, groups="g", re_formula="0",
                    vc_formula={"p": "0 + C(p)", "q": "0 + C(q)", "c": "0 + C(c)"}).fit(reml=True, method="lbfgs")
    assert f["beta"] == pytest.approx(r.params.values[:2], rel=1e-5)
    assert f["se"] == pytest.approx(r.bse.values[:2], rel=0.01)
    vc = dict(zip(sorted(["p", "q", "c"]), r.vcomp))            # statsmodels orders variance components by name
    assert f["var"] == pytest.approx([vc["p"], vc["q"], vc["c"]], rel=1e-3)
    assert f["sigma2"] == pytest.approx(r.scale, rel=1e-4)


def test_warm_start_and_refit_reuse_give_same_answer():
    x, y, p, q, c = data(1)
    m = cr.Crossed(np.column_stack([np.ones(x.size), x]), [p, q, c])
    a = m.fit(y)
    b = m.fit(y, start=a["theta"])
    assert b["beta"] == pytest.approx(a["beta"], rel=1e-6)
    y2 = y[::-1].copy()
    fresh = cr.Crossed(np.column_stack([np.ones(x.size), x]), [p, q, c]).fit(y2)
    assert m.fit(y2)["beta"] == pytest.approx(fresh["beta"], rel=1e-6)   # cached symbolic factor reused on new data


def test_zero_variance_factor_goes_to_boundary():
    rng = np.random.default_rng(2)
    n = 600
    p, q = rng.integers(0, 80, n), rng.integers(0, 80, n)
    y = rng.normal(0, 1, 80)[p] + rng.normal(size=n)
    f = cr.Crossed(np.ones((n, 1)), [p, q]).fit(y)
    assert f["var"][1] < 0.05 and f["var"][0] == pytest.approx(1.0, abs=0.35)
def test_reaches_the_optimum_when_components_are_small():
    """Plan 17l: in cells like a real 3-minute bin (about 2 rows per person, partners and conversations nearly unique, small partner and conversation
    variances) the earlier theta-scale optimiser stopped at a zero component above the optimum (these four seeds: by 2.5 to 5.5 deviance units).
    The fit must reach the minimum of a derivative-free search started from several points (deviance within 1e-6), with and without a warm start."""
    from scipy.optimize import minimize
    for seed in (2, 19, 25, 29):
        rng = np.random.default_rng(seed)
        P = 200; n = 2 * P
        p = rng.integers(0, P, n); q = rng.integers(0, int(n * 0.9), n); c = rng.integers(0, int(n * 0.7), n)
        x = rng.normal(size=n)
        sq, sc = rng.choice([0.05, 0.1, 0.15]), rng.choice([0.1, 0.15, 0.2])
        y = 0.7 * x + rng.normal(0, .4, P)[p] + rng.normal(0, sq, n)[q] + rng.normal(0, sc, n)[c] + rng.normal(0, .85, n)
        m = cr.Crossed(np.column_stack([np.ones(n), x]), [p, q, c])
        ZtY, XtY, yy = m.Z.T @ y, m.X.T @ y, y @ y
        dev = lambda th: m.deviance(np.abs(th), ZtY, XtY, yy)[0]
        best = min(minimize(dev, np.array(s), method="Nelder-Mead", options=dict(xatol=1e-9, fatol=1e-9, maxiter=4000)).fun
                   for s in ([0.5, 0.2, 0.2], [0.5, 0.05, 0.3], [0.5, 0.3, 0.05]))
        for start in (None, np.array([0.5, 0.0, 0.0])):
            assert dev(m.fit(y, start=start)["theta"]) <= best + 1e-6


def test_values_default_is_unchanged():
    """17as point 2(a): values=None and values=[None, ...] give the random-intercept design of ones, and the same fit to 1e-12."""
    x, y, p, q, c = data(3)
    X = np.column_stack([np.ones(x.size), x])
    a = cr.Crossed(X, [p, q, c])
    b = cr.Crossed(X, [p, q, c], values=[None, None, None])
    assert np.all(a.Z.data == 1.0)
    assert (a.Z != b.Z).nnz == 0
    fa, fb = a.fit(y), b.fit(y)
    assert np.max(np.abs(fa["beta"] - fb["beta"])) <= 1e-12
    assert np.max(np.abs(fa["var"] - fb["var"])) <= 1e-12
    with pytest.raises(ValueError):
        cr.Crossed(X, [p, q, c], values=[None, None])


def slope_data(seed, v_slope):
    rng = np.random.default_rng(seed)
    P, Q, k = 150, 200, 4
    p = np.repeat(np.arange(P), k)
    q = rng.integers(0, Q, p.size)
    x = np.tile(np.arange(k) - (k - 1) / 2, P) + rng.normal(0, 0.2, p.size)
    z = rng.normal(size=p.size)
    y = (0.3 + 0.1 * x + 0.4 * z + rng.normal(0, 0.6, P)[p] + rng.normal(0, np.sqrt(v_slope), P)[p] * x
         + rng.normal(0, 0.3, Q)[q] + rng.normal(0, 0.7, p.size))
    return x, z, y, p, q


@pytest.mark.parametrize("seed,v_slope", [(11, 0.05), (12, 0.0), (13, 0.2)])
def test_random_slope_matches_statsmodels(seed, v_slope):
    """17as point 2(b): uncorrelated person intercept and person slope plus a partner intercept, against statsmodels MixedLM (REML, independent
    variance components). The deviance check is done on this code's REML deviance: evaluated at statsmodels' estimates it must not be below this
    fit's minimum and must be within 1e-3 of it (the two programs' log-likelihood constants differ)."""
    import warnings
    import pandas as pd
    import statsmodels.formula.api as smf
    x, z, y, p, q = slope_data(seed, v_slope)
    X = np.column_stack([np.ones(x.size), x, z])
    m = cr.Crossed(X, [p, p, q], values=[None, x, None])
    f = m.fit(y)
    df = pd.DataFrame(dict(y=y, x=x, z=z, p=p, q=q, g=1))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = smf.mixedlm("y ~ x + z", df, groups="g", re_formula="0",
                        vc_formula={"a": "0 + C(p)", "b": "0 + C(p):x", "c": "0 + C(q)"}).fit(reml=True, method="lbfgs")
    vc = dict(zip(["a", "b", "c"], r.vcomp))
    sm_var = np.array([vc["a"], vc["b"], vc["c"]])
    assert f["beta"] == pytest.approx(r.params.values[:3], abs=1e-4)
    for mine, theirs in zip(f["var"], sm_var):
        assert abs(mine - theirs) <= max(1e-2 * abs(theirs), 1e-4)
    ZtY, XtY, yy = m.Z.T @ y, m.X.T @ y, y @ y
    d_mine = m.deviance(f["theta"], ZtY, XtY, yy)[0]
    d_sm = m.deviance(np.sqrt(np.maximum(sm_var, 0) / r.scale), ZtY, XtY, yy)[0]
    assert d_sm >= d_mine - 1e-9 and d_sm - d_mine <= 1e-3
