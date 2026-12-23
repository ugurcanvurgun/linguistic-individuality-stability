"""Run manifest and numbers-only check of the main-study pipeline (called by scripts/run_main.sh).
Usage   .venv/bin/python src/main_manifest.py check DIR            numbers-only check of every CSV in DIR (exit 1 on a non-numeric cell)
        .venv/bin/python src/main_manifest.py manifest DIR MODE    writes DIR/run_manifest.json (MODE = pilot | main)
Manifest holds: package versions, seeds and settings (configs main:), pinned revisions, per-stage runtimes (DIR/stage_times.csv written by the script),
code hashes (sha256 of src/, scripts/, configs/), counts (rows per output file; cohort counts), error counts, and what was not done (topic control).
Only study keys, minutes, counts and numbers; no text from either corpus.
"""
from __future__ import annotations
import csv
import hashlib
import importlib.metadata as md
import json
import platform
import re
import sys
import time
from pathlib import Path
import yaml
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import study_exps as se  # noqa: E402
import make_main_tables  # noqa: E402,F401   (adds the fixed table labels)
PACKAGES = ["numpy", "scipy", "polars", "pandas", "statsmodels", "scikit-sparse", "matplotlib", "spacy", "pyyaml", "pytest"]
NOT_DONE = ["topic control (no fixed pretrained topic-label model is named in the plan; not run)", "Experiment 6 (not part of this paper)",
            "same-category claim across the two corpora (not made)"]
STAGES = {"guard", "downloads", "cohort", "turns", "windows_naturalturn", "windows_audiophile", "exp1", "exp2", "exp3", "exp4", "exp5", "icc", "tables", "figures",
          "numbers_check", "manifest", "check", "total", "download_sample_20_shows", "exp2_one_feature", "exp3_one_category_set", "estimate", "exp1_candor", "exp1_candor_1000_words", "exp1_sporc", "exp2_selfmatch_convergence", "exp2_words500", "exp2_position",
          "exp2_audiophile", "exp2_spread_and_late_bins", "exp3_curves", "exp3_all_minutes", "exp3_candor_aligned", "exp3_position", "exp3_difference", "exp3_within_host", "windows", "downloads_turn_text",
          "check_and_privacy"}
se.LABELS |= STAGES                                      # fixed stage names in stage_times.csv and compute_estimate.csv
def check(d):
    files = [p for p in sorted(Path(d).glob("*.csv")) if not p.name.endswith("_index.csv") and not p.name.startswith("simulation_")]
    # index files list fixed file names; simulation_*.csv are planted-answer checks on invented values (fixed rule and note texts, no corpus data)
    cells, bad = se.check_numbers_only(files)
    print(f"numbers_only_check files={len(files)} cells={cells} non_numeric_cells={bad}")
    return 0 if bad == 0 else 1
def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def versions():
    out = {"python": platform.python_version(), "platform": platform.platform()}
    for p in PACKAGES:
        try:
            out[p] = md.version(p)
        except md.PackageNotFoundError:
            out[p] = None
    return out
def manifest(d, mode):
    d = Path(d)
    cfg = yaml.safe_load((ROOT / "configs/study.yaml").read_text())
    cand_rev = re.search(r'CANDOR_REV="([0-9a-f]{40})"', (ROOT / "scripts/get_data.sh").read_text()).group(1)
    stages = list(csv.DictReader(open(d / "stage_times.csv"))) if (d / "stage_times.csv").exists() else []
    counts = {p.name: sum(1 for _ in open(p)) - 1 for p in sorted(d.glob("*.csv"))}
    flow = ROOT / "outputs/tables/cohort_flow.csv"
    cohort = {f"{r['level']}.{r['step']}": int(float(r["count"])) for r in csv.DictReader(open(flow)) if r["level"].endswith("_cohort")} if flow.exists() else {}
    info = {}
    for p in ("pilot", "main"):
        for suffix in ("", "_audiophile"):
            f = ROOT / f"data/derived/{p}_build_info{suffix}.json"
            if f.exists() and p == mode:
                info[f"windows{suffix}"] = {k: {kk: vv for kk, vv in v.items() if kk != "seconds"} for k, v in json.loads(f.read_text()).items()}
    code = {str(p.relative_to(ROOT)): sha(p) for pat in ("src/*.py", "src/candor/*.py", "scripts/*.sh", "scripts/*.py", "configs/study.yaml") for p in sorted(ROOT.glob(pat))}
    man = dict(mode=mode, written=time.strftime("%Y-%m-%d %H:%M:%S"), versions=versions(),
               seeds_and_settings=dict(main=cfg["main"], parallel=cfg["parallel"], setting_ladder=cfg["setting_ladder"], p4_sim_seed=cfg["p4"]["sim_seed"]),
               pinned_revisions=dict(sporc=cfg["sporc"]["revision"], candor_tabular=cand_rev),
               stage_runtimes_seconds={r["stage"]: float(r["seconds"]) for r in stages}, stage_exit_codes={r["stage"]: int(r["exit"]) for r in stages},
               total_seconds=sum(float(r["seconds"]) for r in stages), output_rows=counts, cohort_counts=cohort, windows=info,
               errors=sum(1 for r in stages if int(r["exit"]) != 0), not_done=NOT_DONE,
               code_sha256=code)
    (d / "run_manifest.json").write_text(json.dumps(man, indent=1, sort_keys=True))
    print(f"manifest written: {d / 'run_manifest.json'} stages={len(stages)} errors={man['errors']}")
    return 0
if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "check":
        sys.exit(check(sys.argv[2]))
    if len(sys.argv) >= 4 and sys.argv[1] == "manifest":
        sys.exit(manifest(sys.argv[2], sys.argv[3]))
    sys.exit(__doc__)
