"""Follow-up J (plan 12i): simulated data with a planted answer (known person, partner, conversation and window variance); recovery checks. Tiny layouts."""
import sys
from pathlib import Path
import numpy as np
import pytest
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))
import followup_j as fj
import followup_jn_common as C
from jn_sim import sim_candor, sim_sporc
FE = ["i_rate", "you_rate"]
PLANT = dict(vp=1.0, vq=0.3, vs=0.4, ve=1.0)
@pytest.fixture(scope="module")
def data():
    return dict(candor=sim_candor(P=90, feats=FE, **PLANT), sporc=sim_sporc(H=90, feats=FE))
@pytest.fixture(scope="module")
def done(data, tmp_path_factory):
    d = tmp_path_factory.mktemp("j")
    work, out = d / "work", d / "out"
    ck = C.Ckpt(work)
    fj.run_points(data, ck, FE, log=lambda *a: None)
    exp1 = []
    rows, bad = fj.validate(ck, data, [], FE)          # no Experiment 1 table: all rows fail
    assert bad > 0
    for corpus, subset, size, fi, f in fj.all_units(data, FE, (500,)):
        c = ck.load("pt_" + fj.unit_key(corpus, subset, size, fi))["comps"]
        exp1.append(dict(corpus=corpus, subset=subset, feature=f, window_words=500, var_person=c[0], var_partner=c[1] if corpus == "candor" else "",
                         var_conversation=c[2], var_window=c[3]))
    return dict(ck=ck, work=work, out=out, exp1=exp1, d=d)
def test_point_components_recover_planted_variances(data, done):
    ck = done["ck"]
    for fi in (0, 2):
        c = ck.load("pt_" + fj.unit_key("candor", "all", 250, fi))["comps"]
        assert np.allclose(c, [PLANT["vp"], PLANT["vq"], PLANT["vs"], PLANT["ve"]], rtol=0.4, atol=0.15), c
    c = np.mean([ck.load("pt_" + fj.unit_key("sporc", "all", 250, fi))["comps"] for fi in (0, 2)], axis=0)
    assert abs(c[0] - 1.0) < 0.3 and abs(c[2] - 0.5) < 0.25 and abs(c[3] - 1.0) < 0.2 and c[1] == 0     # SPoRC: no partner term
def test_validation_passes_on_equal_and_fails_on_changed(data, done):
    rows, bad = fj.validate(done["ck"], data, done["exp1"], FE)
    assert bad == 0 and all(r["passed"] == 1 for r in rows)
    changed = [dict(r) for r in done["exp1"]]
    changed[0]["var_person"] = float(changed[0]["var_person"]) * 3.0
    rows, bad = fj.validate(done["ck"], data, changed, FE)
    assert bad == 1
    with pytest.raises(fj.ValidationFailed):
        fj.run_all(data, done["work"], done["out"], 0, ("validate",), exp1_rows=changed, features=FE, log=lambda *a: None)
def test_amended_rule_accepts_rounding_and_small_shifts_and_rejects_large_ones(data, done):
    ex = [dict(r) for r in done["exp1"]]
    ex[0]["var_person"] = float(ex[0]["var_person"]) * (1 + 5e-5)            # inside the relative 1e-4 and the deviance limit
    rows, bad = fj.validate(done["ck"], data, ex, FE)
    assert bad == 0 and rows[0]["passed"] == 1
    assert all(set(r) >= {"bound", "deviance_j", "deviance_at_exp1", "deviance_difference"} for r in rows)
    ex[0]["var_person"] = float(done["exp1"][0]["var_person"]) * (1 + 5e-3)   # component flag fails, the deviance gate still passes
    rows, bad = fj.validate(done["ck"], data, ex, FE)
    assert bad == 0 and rows[0]["passed"] == 0
def test_tight_fit_never_has_a_higher_deviance_than_the_default_fit(data):
    import crossed_reml as cr
    d = data["candor"].filter(pl_size(250)).sort("person", "conv", "k")
    y = d["i_rate"].to_numpy().astype(float)
    from study_exps import codes
    fac = [codes(d["person"].to_numpy()), codes(d["partner"].to_numpy()), codes(d["conv"].to_numpy())]
    X = np.ones((y.size, 1))
    t = C.crossed_fit_tight(X, fac, y)
    D = cr.Crossed(X, fac)
    loose = D.fit(y)
    dev_loose = D.deviance(loose["theta"], D.Z.T @ y, D.X.T @ y, y @ y)[0]
    assert t["deviance"] <= dev_loose + 1e-9
    assert np.allclose(t["var"], loose["var"], rtol=0.05, atol=1e-3)
def pl_size(n):
    import polars as pl
    return pl.col("size") == n
def test_analytic_formulas_against_hand_values():
    comp = np.array([[1.0, 0.3, 0.2, 2.0]])                       # vp, vq, vs, ve
    q = fj.feature_quantities(comp, 2, 4)
    E = (0.5) / 2 + 2.0 / (2 * 4)
    assert np.isclose(q["reliability"][0], 1 / (1 + E)) and np.isclose(q["sem_raw"][0], np.sqrt(E))
    assert np.isclose(q["mdc_raw"][0], 1.96 * np.sqrt(2) * np.sqrt(E), rtol=1e-3)
    assert np.isclose(q["sem_z"][0], np.sqrt(E) / np.sqrt(3.5)) and np.isclose(q["mdc_bp"][0], q["mdc_raw"][0])      # vp = 1
    assert np.isclose(fj.error_variance(comp, 1, 1)[0], 0.5 + 2.0)
def test_profile_limit_for_two_equal_features_matches_chi_square():
    comps = np.tile(np.array([[1.0, 0.0, 0.5, 1.5]]), (2, 1, 1))              # two identical features, one row
    Z2 = fj.limit_draws(2, 200_000)
    pq = fj.profile_quantities(comps, [(1, 2)], Z2, Z2[:20000])
    tot = 3.0
    Ez = (0.5 + 1.5 / 2) / tot
    assert abs(pq["mdc_limit"][0, 0] - np.sqrt(2 * Ez * 5.991464547)) < 0.01                  # norm^2 / (2 E) is chi-square with 2 df
    assert np.isclose(pq["sem"][0, 0], np.sqrt(2 * Ez)) and np.isclose(pq["mdc_average"][0, 0], 1.96 * np.sqrt(2) * np.sqrt(2 * Ez) / np.sqrt(2), rtol=1e-3)
    assert np.isclose(pq["reliability"][0, 0], (1 / tot) / (1 / tot + Ez))
def test_redraws_empirical_tables_and_resume(data, done, tmp_path):
    if not (ROOT / "outputs/tables/exp1_trait_state.csv").exists():
        pytest.skip("needs outputs/tables (aggregate tables are not part of the package)")
    logs = []
    paths = fj.run_all(data, done["work"], done["out"], 6, ("points", "redraws", "empirical", "tables"), features=FE, exp5_path=None, log=logs.append)
    assert any("redraws" in l for l in logs) and any("empirical" in l for l in logs)
    again = []
    fj.run_all(data, done["work"], done["out"], 6, ("points", "redraws", "empirical", "tables"), features=FE, log=again.append)
    assert again == []                                                           # a rerun recomputes nothing
    import csv
    grid = list(csv.DictReader(open(paths["reliability_grid"])))
    r = [x for x in grid if x["corpus"] == "0" and x["subset"] == "0" and x["feature"] == "0" and x["k"] == "1" and x["n"] == "4"][0]
    truth = PLANT["vp"] / (PLANT["vp"] + (PLANT["vq"] + PLANT["vs"]) / 1 + PLANT["ve"] / 4)
    assert abs(float(r["reliability"]) - truth) < 0.15
    emp = list(csv.DictReader(open(paths["empirical_check"])))
    cell = [x for x in emp if x["corpus"] == "0" and x["feature"] == "0" and x["k"] == "1" and x["n"] == "4"][0]
    assert abs(float(cell["reliability_empirical"]) - truth) < 0.2                # empirical forms recover the planted reliability
    for name in ("profile_grid", "mdc_by_minutes", "thresholds", "counts", "components", "empirical_summary"):
        assert Path(paths[name]).exists()
    mm = [x for x in csv.DictReader(open(paths["mdc_by_minutes"])) if x["feature"] == "0" and x["corpus"] == "0"]
    assert {x["minutes_target"] for x in mm} == {"3.0", "10.0", "30.0"} or {float(x["minutes_target"]) for x in mm} == {3.0, 10.0, 30.0}
    assert {int(x["k_group"]) for x in mm} == {1, 2, 3}
def test_unit_redraw_gives_copies_their_own_partner_codes(data):
    people = C.global_people(data["candor"], "candor")
    U = fj.Unit(data["candor"], "candor", "all", "i_rate", 250, people)
    U.point()
    seen = {}
    orig = C.fit_rows_tight
    C.fit_rows_tight = lambda y, p, q, c, X, starts=(): seen.update(partner=q.copy(), person=p.copy(), n=y.size) or orig(y, p, q, c, X, starts=starts)
    pick = np.zeros(people.size, int)
    pick[:2] = 0                                                                    # person 0 drawn twice (copies 0 and 1)
    pick[2:] = np.arange(2, people.size)
    copyno = np.zeros(people.size, int)
    copyno[1] = 1
    U.redraw(pick, copyno)
    first, second = seen["partner"][seen["person"] == 0], seen["partner"][seen["person"] == 1]
    assert first.size == second.size and set(first).isdisjoint(second)
    C.fit_rows_tight = orig
def test_tables_are_numbers_only(done):
    import csv
    for p in done["out"].glob("followup_J_*.csv"):
        assert C.numbers_only([p]) > 0
def test_worker_pool_gives_the_same_checkpoints_as_the_serial_path(data, done, tmp_path):
    """Engineering check (worker pool): re-draw and empirical chunks computed by a spawn pool equal the serial chunks."""
    import shutil
    ser, par_ = C.Ckpt(tmp_path / "ser"), C.Ckpt(tmp_path / "par")
    for f in done["work"].glob("pt_*.npz"):
        shutil.copy(f, ser.root / f.name)
        shutil.copy(f, par_.root / f.name)
    for ck, nw in ((ser, 1), (par_, 2)):
        fj.run_redraws(data, ck, 6, FE, chunk=3, log=lambda *a: None, workers=nw)
        fj.run_empirical(data, ck, 6, fj.sd_from_points(ck), FE, chunk=3, log=lambda *a: None, workers=nw)
    names = sorted(p.stem for p in ser.root.glob("rd_*.npz")) + sorted(p.stem for p in ser.root.glob("em_*.npz"))
    assert names and names == sorted([p.stem for p in par_.root.glob("rd_*.npz")]) + sorted(p.stem for p in par_.root.glob("em_*.npz"))
    for n in names:
        a, b = ser.load(n), par_.load(n)
        assert a.keys() == b.keys()
        for k in a:
            assert np.allclose(a[k], b[k], rtol=0, atol=1e-12, equal_nan=True), (n, k)
