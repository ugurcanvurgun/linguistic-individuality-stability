import sys
from pathlib import Path
import numpy as np
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import exp1_variance as ev


def make(rng, P=40, k=5, m=6, vp=0.5, vs=0.2, ve=0.3):
    pid, sid, y = [], [], []
    s = 0
    for p in range(P):
        pe = rng.normal(0, np.sqrt(vp))
        for _ in range(k):
            se_ = rng.normal(0, np.sqrt(vs))
            for _ in range(m):
                pid.append(p); sid.append(s); y.append(3 + pe + se_ + rng.normal(0, np.sqrt(ve)))
            s += 1
    return np.array(y), np.array(pid), np.array(sid)


def test_matches_statsmodels_reml():
    import pandas as pd
    import statsmodels.formula.api as smf
    y, pid, sid = make(np.random.default_rng(1), P=30, k=4, m=5)
    f = ev.fit_arrays(y, pid, sid)
    df = pd.DataFrame(dict(y=y, p=pid, s=sid))
    m = smf.mixedlm("y ~ 1", df, groups="p", re_formula="1", vc_formula={"s": "0 + C(s)"}).fit(reml=True, method="lbfgs")
    assert f["sp"] == pytest.approx(float(m.cov_re.iloc[0, 0]), rel=0.02)
    assert f["ss"] == pytest.approx(float(m.vcomp[0]), rel=0.02)
    assert f["se"] == pytest.approx(float(m.scale), rel=0.02)


def test_shares_sum_to_one_and_converge():
    y, pid, sid = make(np.random.default_rng(2))
    f = ev.fit_arrays(y, pid, sid)
    assert f["converged"]
    assert f["share_p"] + f["share_s"] + f["share_e"] == pytest.approx(1.0)


def test_no_between_variance_hits_boundary_or_is_small():
    y, pid, sid = make(np.random.default_rng(3), vp=0.0, vs=0.3, ve=0.7)
    f = ev.fit_arrays(y, pid, sid)
    assert f["share_p"] < 0.1


def test_bootstrap_is_seeded_and_brackets_estimate():
    y, pid, sid = make(np.random.default_rng(4), P=25)
    n, S, Q, ow = ev.session_stats(y, pid, sid)
    a = ev.cluster_bootstrap(n, S, Q, ow, 40, np.random.default_rng(9))
    b = ev.cluster_bootstrap(n, S, Q, ow, 40, np.random.default_rng(9))
    assert [x["share_p"] for x in a] == [x["share_p"] for x in b]
    lo, hi = ev.pct_interval([x["share_p"] for x in a])
    assert lo < ev.fit_reml(n, S, Q, ow)["share_p"] < hi


def test_drift_test_detects_slope_and_not_noise():
    rng = np.random.default_rng(5)
    owner = np.repeat(np.arange(40), 6)
    week = np.tile(np.arange(6.0), 40)
    noise = rng.normal(0, 1, owner.size)
    _, lo, hi, rej_null = ev.drift_test(noise, week, owner, 200, rng)
    assert not rej_null
    _, _, _, rej = ev.drift_test(noise + 0.8 * week, week, owner, 200, rng)
    assert rej


def test_session_stats_counts():
    n, S, Q, ow = ev.session_stats(np.array([1., 2, 3, 4, 5]), np.array([0, 0, 0, 1, 1]), np.array([0, 0, 1, 2, 2]))
    assert list(n) == [2, 1, 2] and list(S) == [3, 3, 9] and list(ow) == [0, 0, 1]
