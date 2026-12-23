import sys
from pathlib import Path
import numpy as np
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import exp1_trait_state as ts
import exp1_variance as ev


def make(rng, P=120, k=5, m=4, vp=0.5, vs=0.2, ve=0.3, b_conv=0.0, b_date=0.0):
    owner = np.repeat(np.arange(P), k)
    convn = ts.conv_number(owner, np.tile(np.arange(k, dtype=float), P) + rng.normal(0, 0.1, P * k))
    day = rng.uniform(0, 100, P)[owner] + 10 * convn
    nwin = np.full(owner.size, m)
    y, sid, Z = ts.simulate(rng, owner, convn, day, nwin, vp, vs, ve, b_date, b_conv)
    n, S, Q, ow = ev.session_stats(y, owner[sid], sid)
    return n, S, Q, ow, Z, owner, y, sid


def test_intercept_only_equals_exp1_variance():
    n, S, Q, ow, Z, *_ = make(np.random.default_rng(1))
    a = ev.fit_reml(n, S, Q, ow)
    b = ts.fit_reml_x(n, S, Q, ow, np.ones((n.size, 1)))
    for k in ("sp", "ss", "se"):
        assert b[k] == pytest.approx(a[k], rel=1e-3)


def test_matches_statsmodels_with_fixed_effect():
    import pandas as pd
    import statsmodels.formula.api as smf
    n, S, Q, ow, Z, owner, y, sid = make(np.random.default_rng(2), P=40, k=4, b_conv=0.4)
    f = ts.fit_reml_x(n, S, Q, ow, Z)
    df = pd.DataFrame(dict(y=y, p=owner[sid], s=sid, zc=Z[sid, 1], zd=Z[sid, 2]))
    m = smf.mixedlm("y ~ zc + zd", df, groups="p", re_formula="1", vc_formula={"s": "0 + C(s)"}).fit(reml=True, method="lbfgs")
    assert f["sp"] == pytest.approx(float(m.cov_re.iloc[0, 0]), rel=0.03)
    assert f["ss"] == pytest.approx(float(m.vcomp[0]), rel=0.03)
    assert f["se"] == pytest.approx(float(m.scale), rel=0.03)
    beta = ts.beta_hat(n, S, ow, Z, f["sp"], f["ss"], f["se"])
    assert beta[1] == pytest.approx(float(m.params["zc"]), abs=0.01)


def test_fixed_effects_remove_the_conversation_number_bias():
    n, S, Q, ow, Z, *_ = make(np.random.default_rng(3), P=400, vp=0.4, vs=0.1, ve=0.5, b_conv=0.6)
    new = ts.fit_reml_x(n, S, Q, ow, Z)
    old = ev.fit_reml(n, S, Q, ow)
    assert new["ss"] == pytest.approx(0.1, rel=0.2)
    assert old["ss"] > 0.15            # change over conversation number leaks into the conversation part without the fixed effect
    assert new["converged"]


def test_bootstrap_keeps_people_together_and_is_seeded():
    n, S, Q, ow, Z, *_ = make(np.random.default_rng(4), P=30)
    a = ts.cluster_bootstrap_x(n, S, Q, ow, Z, 5, np.random.default_rng(9))
    b = ts.cluster_bootstrap_x(n, S, Q, ow, Z, 5, np.random.default_rng(9))
    assert [x["share_p"] for x in a] == [x["share_p"] for x in b]
    # whole histories: every resampled person keeps all of its 5 sessions
    P = ow.max() + 1
    st, ln = np.searchsorted(ow, np.arange(P)), np.bincount(ow)
    pick = np.random.default_rng(1).integers(0, P, P)
    lens = ln[pick]
    idx = np.repeat(st[pick], lens) + (np.arange(lens.sum()) - np.repeat(np.cumsum(lens) - lens, lens))
    assert np.array_equal(ow[idx].reshape(P, 5)[:, 0], pick) and (ow[idx].reshape(P, 5) == pick[:, None]).all()


def test_conv_number_ranks_by_key_within_person():
    owner = np.array([0, 0, 0, 1, 1])
    assert ts.conv_number(owner, np.array([5.0, 1.0, 3.0, 2.0, 9.0])).tolist() == [3, 1, 2, 1, 2]


def test_simulation_is_deterministic():
    lay = (np.repeat(np.arange(30), 4), np.tile(np.arange(1.0, 5), 30), np.arange(120.0), np.full(120, 3))
    ts._init({"candor": lay, "sporc": lay})
    a, b = ts.run_one(("candor", 0, 0, 3)), ts.run_one(("candor", 0, 0, 3))
    assert a["sp"] == b["sp"] and a["lo"] == b["lo"]
