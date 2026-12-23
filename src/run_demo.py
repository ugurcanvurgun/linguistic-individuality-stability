"""Demo: the real pipeline on the synthetic sample data (sample_data/), from window features to the model fits, one set of tables and the figures.
Usage   .venv/bin/python src/run_demo.py [--out outputs_demo] [--features a,b,...] [--draws N] [--workers N] [--no-sporc]
        (or `make demo`)

THE NUMBERS THIS WRITES ARE NOT THE PAPER'S. The data are invented (scripts/make_sample_data.py), and the demo uses very few shuffles and
bootstrap draws (default 20 each, the paper's run uses 1,000). It only shows that the code runs end to end and what its outputs look like.

How it works. The scripts of the full run read a fixed folder layout (data/candor, data/sporc, data/private, data/derived). The demo copies the code
and the sample files into <out>/work in that layout and runs the same scripts there, in the same order as scripts/run_main.sh:
  prepare (keys)  ->  main_cohort.py  ->  build_windows.py  ->  study_exps.py exp1 exp2 exp3 exp4 exp5 icc  ->  make_main_tables.py  ->  make_main_figures.py
Nothing outside <out> is written. Result: <out>/tables/*.csv and <out>/figures/*.png (each folder holds a NOT_THE_PAPERS_NUMBERS.txt).
The demo leaves out the two audio-dependent sensitivity fits (Audiophile turn model) and everything that needs the full corpora.
"""
from __future__ import annotations
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
NOTICE = ("NOT THE PAPER'S NUMBERS.\nThese files come from the synthetic sample data (invented text, 36 invented speakers, 24 invented hosts) and from a demo run with\n"
          "very few shuffles and bootstrap draws. They show that the code runs and what its outputs look like. They say nothing about the corpora\n"
          "or the study's results.\n")
def log(msg):
    print(msg, flush=True)
def prepare(out: Path, sample: Path, workers: int) -> Path:
    work = out / "work"
    if work.exists():
        shutil.rmtree(work)
    ign = shutil.ignore_patterns("__pycache__", "*.pyc")
    shutil.copytree(HERE, work / "src", ignore=ign)
    (work / "configs").mkdir(parents=True)
    cfg = (ROOT / "configs/study.yaml").read_text()
    cfg = re.sub(r"(?m)^(\s+workers:\s*)\d+", rf"\g<1>{workers}", cfg)
    cfg = re.sub(r"(?m)^(\s+max_workers:\s*)\d+", rf"\g<1>{workers}", cfg)
    cfg = re.sub(r"(?m)^(\s+min_free_gb:\s*)[\d.]+", r"\g<1>0", cfg)          # the demo needs little memory; no pause for free memory
    (work / "configs/study.yaml").write_text(cfg)
    data = work / "data"
    shutil.copytree(sample / "candor", data / "candor")
    shutil.copytree(sample / "sporc/metadata", data / "sporc/metadata")
    shutil.copytree(sample / "sporc/turns", data / "turns_cache_main")
    (work / "outputs/tables").mkdir(parents=True)
    (work / "data/derived").mkdir(parents=True)
    return work
def stage(work: Path, name: str, args: list, times: list):
    env = dict(os.environ, STUDY1_MAIN_RUN="1", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1", MKL_NUM_THREADS="1",
               PYTHONUNBUFFERED="1", PYTHONDONTWRITEBYTECODE="1")
    env.pop("STUDY1_CANDOR_RAW_ZIP", None)
    (work / "logs").mkdir(exist_ok=True)
    logf = work / "logs" / f"{name}.log"
    t0 = time.time()
    with open(logf, "w") as fh:
        rc = subprocess.run([sys.executable] + args, cwd=work, env=env, stdout=fh, stderr=subprocess.STDOUT).returncode
    dt = time.time() - t0
    times.append((name, round(dt, 1), rc))
    if rc != 0:
        tail = "".join(open(logf).readlines()[-15:])
        raise SystemExit(f"demo stage {name} failed (exit {rc}); log {logf}\n{tail}")
    if name.startswith("exp") or name == "icc":     # as scripts/run_main.sh: any task error fails the stage (skips by design are not errors)
        info = json.loads(open(logf).read().strip().splitlines()[-1])
        errs = sum(v.get("errors", 0) for v in info.values() if isinstance(v, dict))
        if errs:
            raise SystemExit(f"demo stage {name}: {errs} task errors; log {logf}")
    log(f"  {name}: ok, {dt:.0f} s")
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "outputs_demo"))
    ap.add_argument("--sample", default=str(ROOT / "sample_data"))
    ap.add_argument("--draws", type=int, default=20, help="shuffles, bootstrap draws and Experiment 1 bootstrap draws (paper: 1,000 each)")
    ap.add_argument("--features", help="comma-separated feature names to fit (default: all)")
    ap.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 2))
    ap.add_argument("--no-sporc", action="store_true", help="skip Experiment 3 (podcast hosts)")
    a = ap.parse_args(argv)
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    log("DEMO on synthetic sample data. The numbers are NOT the paper's.")
    work = prepare(out, Path(a.sample).resolve(), a.workers)
    times: list = []
    s = ["src/study_exps.py"]
    over = ["--cohort", "main", "--out", "outputs/tables", "--shuffles", str(a.draws), "--bootstrap", str(a.draws), "--exp1-bootstrap", str(a.draws)]
    if a.features:
        over += ["--features", a.features]
    stage(work, "prepare_keys", ["src/demo_prepare.py"], times)
    stage(work, "cohort", ["src/main_cohort.py"], times)
    stage(work, "windows", ["src/build_windows.py", "--cohort", "main"], times)
    for e in ("exp1", "exp2", "exp3", "exp4", "exp5", "icc"):
        if e == "exp3" and a.no_sporc:
            continue
        stage(work, e, s + [e] + over, times)
    stage(work, "tables", ["src/make_main_tables.py", "--src", "outputs/tables", "--out", "outputs/tables"], times)
    stage(work, "figures", ["src/make_main_figures.py", "--src", "outputs/tables", "--out", "outputs/figures"], times)
    for d in ("tables", "figures"):
        if (out / d).exists():
            shutil.rmtree(out / d)
        shutil.copytree(work / "outputs" / d, out / d)
        (out / d / "NOT_THE_PAPERS_NUMBERS.txt").write_text(NOTICE)
    (out / "NOT_THE_PAPERS_NUMBERS.txt").write_text(NOTICE)
    with open(out / "stage_times.csv", "w") as fh:
        fh.write("stage,seconds,exit\n" + "".join(f"{n},{s_},{r}\n" for n, s_, r in times))
    n_t, n_f = len(list((out / "tables").glob("*.csv"))), len(list((out / "figures").glob("*.png")))
    log(f"Done in {time.time() - t0:.0f} s: {n_t} tables in {out / 'tables'} (start with table2_variance_shares.csv), {n_f} figures in {out / 'figures'} "
        f"(start with figure1_minutes_curve.png).")
    log("REMINDER: these numbers come from invented data and a few draws. They are NOT the paper's.")
    return 0
if __name__ == "__main__":
    sys.exit(main())
