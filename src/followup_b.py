"""Follow-up B (research plan section 12e B; added after the main results): weight split per 3-minute bin, invented-data check (R5 rule).
Layout only comes from data/derived/layout_candor_main.parquet (via exp2_minutes.load_windows: 250-word stretches tagged with their minute, bins 0..10);
no feature value and no text is read. Values are invented.
Model per bin (plan 12e B): y = intercept + (1|person) + (1|partner) + (1|person-call) + residual, exact crossed REML (src/crossed_reml.py).
Check, written before any run (rules as in the Experiment 1 partner check, src/exp1_partner.py, repeat 1; never tuned):
  settings (person, partner, person-call, residual variance) typical (0.4, 0.1, 0.2, 0.3), no_partner (0.5, 0, 0.2, 0.3), large_partner (0.3, 0.3, 0.2, 0.2);
  100 invented datasets per setting (plan 12e B); person and partner effects and person-call effects drawn once per dataset and shared by the bins
  of that dataset, a new residual per stretch; the model is fitted separately in every bin 0..10; 200 person re-draws per fit (whole histories,
  copy-specific partner codes) for the interval of the person share.
  R5 rule applied to EACH bin and setting: every planted variance recovered within 10% (mean of the REML estimates over datasets; a planted zero
  within 0.05 of the total variance) and the 95% re-draw interval covering the planted person share in at least 90% of datasets.
  The check passes only if every bin passes in every setting (stricter than a pooled reading; fixed here before the run). Failure = report and stop B.
  Seeds SeedSequence([20261231, setting, replicate]).
Usage: python src/followup_b.py check [--reps N] [--boot N] [--out DIR]
"""
from __future__ import annotations
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import par  # noqa: E402
import exp2_minutes as e2  # noqa: E402
import exp1_partner as xp  # noqa: E402
import exp1_variance as ev  # noqa: E402
import followup_a as fa  # noqa: E402
SEED_B = 20261231
SETTINGS = xp.SETTINGS
LABEL = "added after the main results"
_G = {}
def _init(W):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    _G["W"] = W
def simulate(rng, W, vp, vq, vs, ve):
    """One invented dataset on the layout: person, partner and person-call effects drawn once; new residual for every stretch."""
    ep = rng.normal(0, np.sqrt(vp), W["n_people"])[W["person"]]
    pq, qinv = np.unique(W["partner"], return_inverse=True)
    eq = rng.normal(0, np.sqrt(vq), pq.size)[qinv]
    es = rng.normal(0, np.sqrt(vs), W["n_calls"])[W["call"]]
    return 10.0 + ep + eq + es + rng.normal(0, np.sqrt(ve), W["person"].size)
def bin_arrays(W, y, b):
    m = W["bin"] == b
    codes = lambda a: np.unique(a, return_inverse=True)[1]
    return y[m], codes(W["person"][m]), codes(W["partner"][m]), codes(W["call"][m]), np.ones((int(m.sum()), 1))
def run_one(task):
    si, rep, boot = task
    W = _G["W"]
    _, vp, vq, vs, ve = SETTINGS[si]
    ss = np.random.SeedSequence([SEED_B, si, rep]).spawn(2)
    y = simulate(np.random.default_rng(ss[0]), W, vp, vq, vs, ve)
    rng = np.random.default_rng(ss[1])
    out = []
    for b in range(W["n_bins"]):
        yy, person, partner, call, X = bin_arrays(W, y, b)
        f = xp.fit_rows(yy, person, partner, call, X)
        bs = xp.bootstrap(yy, person, partner, call, X, boot, rng, start=f["theta"])
        lo, hi = ev.pct_interval([x["share_p"] for x in bs])
        out.append(dict(bin=b, vp=f["vp"], vq=f["vq"], vs=f["vs"], ve=f["ve"], share_p=f["share_p"], conv=f["converged"], lo=lo, hi=hi))
    return si, out
def summarise(res, reps, n_bins):
    rows = []
    for si, (name, vp, vq, vs, ve) in enumerate(SETTINGS):
        tot = vp + vq + vs + ve
        sets = [o for s, o in res if s == si]
        for b in range(n_bins):
            r = [o[b] for o in sets]
            ok_all = True
            rec = {}
            for k, lab, pl_ in (("vp", "person", vp), ("vq", "partner", vq), ("vs", "conversation", vs), ("ve", "residual", ve)):
                m = float(np.nanmean([x[k] for x in r]))
                ok = (abs(m) / tot <= xp.ZERO_ABS_TOL) if pl_ == 0 else (abs(m - pl_) / pl_ <= xp.REL_TOL)
                rec[lab] = (m, ok)
                ok_all &= ok
            cov = float(np.mean([(x["lo"] <= vp / tot <= x["hi"]) for x in r]))
            ok_all &= cov >= xp.COVERAGE_MIN
            rows.append(dict(setting=name, bin=b, datasets=len(r), planted_person=vp, recovered_person=round(rec["person"][0], 4), person_ok=rec["person"][1],
                             planted_partner=vq, recovered_partner=round(rec["partner"][0], 4), partner_ok=rec["partner"][1],
                             planted_conversation=vs, recovered_conversation=round(rec["conversation"][0], 4), conversation_ok=rec["conversation"][1],
                             planted_residual=ve, recovered_residual=round(rec["residual"][0], 4), residual_ok=rec["residual"][1],
                             person_share_planted=round(vp / tot, 4), person_share_mean=round(float(np.mean([x["share_p"] for x in r])), 4),
                             coverage_person_share=round(cov, 3), converged_share=round(float(np.mean([x["conv"] for x in r])), 3),
                             result="PASS" if ok_all else "FAIL", label=LABEL))
    return rows
def run_check(reps, boot, out):
    W = e2.load_windows()
    nw, mn = par.workers()
    tasks = ((si, r, boot) for si in range(len(SETTINGS)) for r in range(reps))
    with mp.Pool(nw, initializer=_init, initargs=(W,)) as pool:
        res = list(pool.imap(run_one, par.guarded(tasks, mn), chunksize=1))
    rows = summarise(res, reps, W["n_bins"])
    fa.write_csv(out / "followup_B_check.csv", rows)
    npass = sum(r["result"] == "PASS" for r in rows)
    overall = "PASS" if npass == len(rows) else "FAIL"
    return dict(overall=overall, bin_setting_cells=len(rows), cells_passed=npass, layout=dict(people=W["n_people"], person_calls=W["n_calls"], stretches=int(W["person"].size)),
                workers=nw)
# ----------------------------------------------------------------------------------------------- real-data split (author decision 30 Nov 2026)
# Added after the main results. The invented-data check above missed the R5 rule in 4 of 33 bin-setting cells (typical bin 4, large_partner bins 3 and 9:
# person-share coverage 0.88-0.89 against 0.90; no_partner bin 10: person-call variance 0.170 against 0.200 planted); 29 cells passed. The author accepted a looser
# reading and asked for the real-data split. Rule and check code are NOT changed. Real run, fixed before it ran: CANDOR main cohort, 250-word stretches, bins 0..10
# (3 minutes each), the 16 validated features, per feature and bin the crossed REML y = intercept + (1|person) + (1|partner) + (1|person-call) + residual
# (value as stored, shares are scale free), 1000 person re-draws (copy-specific partner codes, warm start from the point fit), 95% percentile intervals.
# A bin is reported as MISSING (not imputed) if fewer than MIN_TWO_CALLS people have stretches in 2+ calls in that bin, or if the fit fails.
# Seeds SeedSequence([20261231, 99, crc32(feature), bin]).
MIN_TWO_CALLS = 20
CHECK_NOTE = ("Invented-data check missed the pre-set rule in 4 of 33 bin-setting cells (typical bin 4, large_partner bins 3 and 9: person-share coverage 0.88-0.89 "
              "against 0.90; no_partner bin 10: person-call variance 0.170 against 0.200 planted); the other 29 cells passed. The author accepted a looser reading.")
def _init_real(data):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    _G["data"] = data
def real_table(feature, S_words, max_bin):
    import polars as pl
    d = _G["data"].filter((pl.col("size") == S_words) & pl.col(feature).is_not_null() & pl.col(feature).is_not_nan())
    people = sorted(set(d["person"].to_list()))
    pidx = {p: i for i, p in enumerate(people)}
    extra = {}
    partner = np.array([pidx[q] if q in pidx else extra.setdefault(q, len(people) + len(extra)) for q in d["partner"].to_list()])
    person = np.array([pidx[p] for p in d["person"].to_list()])
    call = np.unique((d["person"].to_numpy().astype(str) + "|" + d["conv"].to_numpy().astype(str)), return_inverse=True)[1]
    b = np.floor(d["minute"].to_numpy() / e2.BIN_MIN).astype(int)
    return d[feature].to_numpy().astype(float), person, partner, call, b
def run_real(task):
    import zlib
    feature, b, boot, words = task
    base = dict(feature=feature, bin=b, label=LABEL)
    y, person, partner, call, bn = real_table(feature, words, None)
    m = bn == b
    if not m.any():
        return dict(base, status="missing", reason="no stretches")
    y, person, partner, call = y[m], person[m], partner[m], call[m]
    codes = lambda a: np.unique(a, return_inverse=True)[1]
    calls_per_person = {}
    for p, c in set(zip(person.tolist(), call.tolist())):
        calls_per_person[p] = calls_per_person.get(p, 0) + 1
    two = sum(v >= 2 for v in calls_per_person.values())
    base.update(people=len(calls_per_person), person_calls=int(np.unique(call).size), stretches=int(y.size), people_with_2plus_calls=int(two))
    if two < MIN_TWO_CALLS:
        return dict(base, status="missing", reason=f"fewer than {MIN_TWO_CALLS} people with 2+ calls in the bin")
    person, partner, call = codes(person), codes(partner), codes(call)
    X = np.ones((y.size, 1))
    try:
        f = xp.fit_rows(y, person, partner, call, X)
        rng = np.random.default_rng(np.random.SeedSequence([SEED_B, 99, zlib.crc32(feature.encode()), b]))
        bs = xp.bootstrap(y, person, partner, call, X, boot, rng, start=f["theta"])
    except Exception as e:  # reported as missing, never imputed
        return dict(base, status="missing", reason=f"fit failed: {type(e).__name__}")
    out = dict(base, status="ok", reason="", converged=bool(f["converged"]), boundary=bool(f["boundary"]), redraws=len(bs),
               redraws_nonfinite=int(sum(not np.isfinite(x["share_p"]) for x in bs)))
    for k, lab in (("p", "person"), ("q", "partner"), ("s", "conversation"), ("e", "residual")):
        lo, hi = ev.pct_interval([x["share_" + k] for x in bs])
        out.update({f"{lab}_share": round(float(f["share_" + k]), 4), f"{lab}_share_lo": round(float(lo), 4), f"{lab}_share_hi": round(float(hi), 4)})
    out.update(var_person=float(f["vp"]), var_partner=float(f["vq"]), var_conversation=float(f["vs"]), var_residual=float(f["ve"]))
    return out
def run_real_split(boot, out, features=None, words=250):
    import yaml
    import polars as pl
    import study_exps as S
    m = yaml.safe_load((ROOT / "configs/study.yaml").read_text())["main"]
    max_bin = int(m["max_bin"])
    data = pl.read_parquet(ROOT / "data/derived/main_candor_windows.parquet")
    feats = [f for f in S.CANDOR_FEATURES if features is None or f in features]
    nw, mn = par.workers()
    tasks = [(f, b, boot, words) for f in feats for b in range(max_bin + 1)]
    with mp.Pool(nw, initializer=_init_real, initargs=(data,)) as pool:
        rows = list(pool.imap(run_real, par.guarded(tasks, mn), chunksize=1))
    for r in rows:
        r["check_note"] = "invented-data check missed in 4 of 33 cells, 29 passed"
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    rows = [{k: r.get(k, "") for k in keys} for r in rows]
    fa.write_csv(out / "followup_B_real_split.csv", rows)
    fam = {}
    for r in rows:
        if r["status"] == "ok":
            fam.setdefault((S.FAMILY[r["feature"]], r["bin"]), []).append(r)
    frows = [dict(family=k[0], bin=k[1], minutes=f"{3 * k[1]}-{3 * k[1] + 3}", features=len(v), label=LABEL,
                  **{f"{p}_share_mean": round(float(np.mean([x[f"{p}_share"] for x in v])), 4) for p in ("person", "partner", "conversation", "residual")})
             for k, v in sorted(fam.items())]
    fa.write_csv(out / "followup_B_real_split_by_family.csv", frows)
    return dict(features=len(feats), bins=max_bin + 1, cells=len(rows), cells_ok=sum(r["status"] == "ok" for r in rows),
                cells_missing=sum(r["status"] == "missing" for r in rows), cells_unconverged=sum(r["status"] == "ok" and not r["converged"] for r in rows),
                people=int(data["person"].n_unique()), workers=nw)
if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    arg = lambda k, d: type(d)(sys.argv[sys.argv.index(k) + 1]) if k in sys.argv else d
    out = Path(arg("--out", str(fa.OUT)))
    if mode == "real":
        t0 = time.time()
        boot = arg("--boot", 1000)
        info = run_real_split(boot, out, features=(arg("--features", "").split(",") if "--features" in sys.argv else None))
        info.update(step="12e B real-data split", redraws=boot, seed=f"SeedSequence([{SEED_B}, 99, crc32(feature), bin])", runtime_seconds=round(time.time() - t0),
                    versions=fa.versions(), code_hashes=fa.sha(__file__, HERE / "exp1_partner.py", HERE / "crossed_reml.py"), label=LABEL,
                    invented_data_check=CHECK_NOTE, OMP_NUM_THREADS=os.environ.get("OMP_NUM_THREADS"))
        fa.append_manifest(info, out)
        print(json.dumps(info))
        sys.exit(0)
    if mode != "check":
        sys.exit(__doc__)
    t0 = time.time()
    reps, boot = arg("--reps", 100), arg("--boot", 200)
    info = run_check(reps, boot, out)
    info.update(step="12e B invented-data check (R5 rule)", datasets_per_setting=reps, redraws=boot, seed=f"SeedSequence([{SEED_B}, setting, replicate])",
                runtime_seconds=round(time.time() - t0), versions=fa.versions(),
                code_hashes=fa.sha(__file__, HERE / "exp1_partner.py", HERE / "exp2_minutes.py", HERE / "crossed_reml.py"), label=LABEL,
                OMP_NUM_THREADS=os.environ.get("OMP_NUM_THREADS"))
    fa.append_manifest(info, out)
    print(json.dumps(info))
