"""Follow-up W11b fits (17ae point 5): G version 40 (version 4 with content-word-only topic components): point fits and 1,000 shuffles by the G code,
1,000 M2 re-draws by the W4 code (series 4), M2p tables, and the 16m rule for the pronoun contrast against W4's version 4. Mac only.
Usage: STUDY1_MAIN_RUN=1 OMP_NUM_THREADS=1 python src/followup_w11b_fit.py [--reps N]"""
from __future__ import annotations
import argparse, csv, multiprocessing as mp, os, sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import followup_g as g  # noqa: E402
import followup_w4 as w4  # noqa: E402
import par  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=1000)
    a = ap.parse_args(argv)
    if os.environ.get("STUDY1_MAIN_RUN") != "1":
        sys.exit("set STUDY1_MAIN_RUN=1")
    log = lambda m: print(time.strftime("%H:%M:%S"), m, flush=True)
    spec = w4.spec_of(4)
    nw, mn = par.workers()
    g.compute([(spec, a.reps, 0)], g.WORK, nw, mn, log)
    tasks = [(4, r0, min(r0 + w4.BLOCK, a.reps), str(w4.WORK)) for r0 in range(0, a.reps, w4.BLOCK) if not w4.chunk_path(w4.WORK, 4, r0).exists()]
    log(f"M2 chunks to run: {len(tasks)}")
    with mp.get_context("spawn").Pool(nw) as pool:
        for i, _ in enumerate(pool.imap_unordered(w4.task, par.guarded(iter(tasks), mn), chunksize=1)):
            if (i + 1) % 10 == 0:
                log(f"  {i + 1}/{len(tasks)}")
    if a.reps != 1000:
        log("test run: shuffles and draws computed; the tables need 1,000 replicates"); return
    rr, sr, cr_ = w4.tables_for(4, a.reps, w4.WORK)
    old = {(r["row_type"], r["name"]): r for r in csv.DictReader(open(g.OUT / "followup_W4_ratio_contrast.csv")) if r["series"] == "G4"}
    rule = []
    for r in rr:
        o = old[(r["row_type"], r["name"])]
        if r["row_type"] == "feature" and r["name"] not in ("pronoun_rate",):
            continue
        same_sign = (float(o["contrast_C"]) > 0) == (r["contrast_C"] > 0) and (float(o["C_lo"]) > 0) == (r["C_lo"] > 0)
        rule.append(dict(row_type=r["row_type"], name=r["name"], C_v4=float(o["contrast_C"]), C_lo_v4=float(o["C_lo"]), C_hi_v4=float(o["C_hi"]),
                         C_v40=r["contrast_C"], C_lo_v40=r["C_lo"], C_hi_v40=r["C_hi"], ratio_v4=float(o["ratio"] or "nan"), ratio_v40=r["ratio"],
                         buildup_v4=o["buildup_claimed"] == "True", buildup_v40=r["buildup_claimed"],
                         wording=("robust to content-word-only adjustment" if (same_sign and r["C_lo"] > 0) else "depends on the adjustment")
                         if r["name"] == "pronoun_rate" else ""))
    for r in rr + sr:
        r["series"] = "G40"
    g.write_csv(g.OUT / "followup_W11b_ratio_contrast.csv", rr)
    g.write_csv(g.OUT / "followup_W11b_series.csv", sr)
    g.write_csv(g.OUT / "followup_W11b_counts.csv", cr_)
    g.write_csv(g.OUT / "followup_W11b_compare_v4.csv", rule)
    for x in rule:
        log(f"{x['name']}: v4 C {x['C_v4']:.4f} [{x['C_lo_v4']:.4f}, {x['C_hi_v4']:.4f}]  v40 C {x['C_v40']:.4f} [{x['C_lo_v40']:.4f}, {x['C_hi_v40']:.4f}] {x['wording']}")


if __name__ == "__main__":
    main()
