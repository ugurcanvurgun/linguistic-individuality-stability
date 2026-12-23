#!/usr/bin/env bash
# One command for the Study 1 main pipeline (Experiments 1-5, tables, figures, manifest, checks).
#   scripts/run_main.sh pilot   rehearsal on the 50 pilot people and hosts at main settings (1,000 shuffles/bootstraps) -> pilot_v2/main_pipeline/
#   scripts/run_main.sh main    THE MAIN RUN -> outputs/ ; needs data/private/main_run_approved (create it with touch after you have read the CANDOR license)
# Stages (markers in data/derived/run_state_MODE/ make a rerun resume after the last finished stage; --restart clears them):
#   guard, downloads, cohort, turns, windows_naturalturn, windows_audiophile, exp1..exp5, icc (opening-stretch check), tables, figures, numbers_check, manifest, check (pytest)
# Run long jobs as:  nohup scripts/run_main.sh main < /dev/null > data/derived/main_run.log 2>&1 &
# Workers and the memory guard come from configs/study.yaml (parallel.workers, at most 6; src/par.py); OMP_NUM_THREADS=1 per worker.
# The main mode reads the main-cohort feature values; it refuses to run without data/private/main_run_approved.
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; cd "$ROOT"
MODE="${1:-}"; [[ "$MODE" == "pilot" || "$MODE" == "main" ]] || { echo "usage: scripts/run_main.sh {pilot|main} [--restart]"; exit 2; }
PY=.venv/bin/python
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
STATE="data/derived/run_state_$MODE"; mkdir -p "$STATE"
[[ "${2:-}" == "--restart" ]] && rm -f "$STATE"/*.done
if [[ "$MODE" == "main" ]]; then OUT=outputs/tables; FIG=outputs/figures; export STUDY1_MAIN_RUN=1; else OUT=pilot_v2/main_pipeline; FIG=pilot_v2/main_pipeline/figures; fi
mkdir -p "$OUT" "$FIG"
TIMES="$OUT/stage_times.csv"; [[ -f "$TIMES" ]] || echo "stage,seconds,exit" > "$TIMES"
ERRORS=0
stage() {   # stage NAME command...
  local name="$1"; shift
  if [[ -f "$STATE/$name.done" ]]; then echo "== $name: done earlier, skipped"; return 0; fi
  echo "== $name: $(date '+%H:%M:%S')"
  local t0=$SECONDS; "$@"; local rc=$?
  local dt=$((SECONDS - t0))
  grep -v "^$name," "$TIMES" > "$TIMES.tmp"; mv "$TIMES.tmp" "$TIMES"; echo "$name,$dt,$rc" >> "$TIMES"
  if [[ $rc -ne 0 ]]; then echo "== $name FAILED (exit $rc)"; ERRORS=$((ERRORS + 1)); return $rc; fi
  touch "$STATE/$name.done"; echo "== $name: ok ${dt}s"
}
guard() {
  if grep -Eq '^\|[[:space:]]*[0-9]{4}' data/candor/REMOVALS.md; then echo "REMOVALS.md lists a removal: handle it (licence clause 8) before any run"; return 1; fi
  if [[ "$MODE" == "main" && ! -f data/private/main_run_approved ]]; then echo "data/private/main_run_approved is missing: create it (touch) after you have read the CANDOR license"; return 1; fi
  echo "guard ok (no listed removal; mode $MODE)"
}
downloads() { if [[ "$MODE" == "main" ]]; then scripts/get_data.sh all; else echo "pilot rehearsal: data already local"; fi; }
cohort()    { if [[ "$MODE" == "main" ]]; then $PY src/main_cohort.py; else echo "pilot rehearsal: main cohort counts already written (metadata only)"; fi; }   # exit 3 = fewer than half of the hosts qualify: stop
turns()     { if [[ "$MODE" == "main" ]]; then $PY scripts/fetch_sporc_turns.py --from-main-cohort; else echo "pilot rehearsal: pilot turns cached"; fi; }
exps() {    # fails when the experiment reports any task error (skips by design are not errors)
  $PY src/study_exps.py "$1" --cohort "$MODE" --out "$OUT" > "$STATE/$1.out" || return 1
  tail -n 1 "$STATE/$1.out" > "$STATE/$1.json"; cut -c1-300 "$STATE/$1.json"
  $PY -c "import json,sys; d=json.load(open(sys.argv[1])); e=d[sys.argv[2]]['errors']; print('task errors:', e); sys.exit(1 if e else 0)" "$STATE/$1.json" "$1"
}
numbers()   { $PY src/main_manifest.py check "$OUT"; }
checks() {
  $PY -m pytest -q -p no:cacheprovider > "$STATE/check.log" 2>&1; tail -n 3 "$STATE/check.log"
  ! grep -Eq "(FAILED|[0-9]+ failed)" "$STATE/check.log"
}
stage guard guard || exit 1
stage downloads downloads || exit 1
stage cohort cohort || exit $?
stage turns turns || exit 1
stage windows_naturalturn $PY src/build_windows.py --cohort "$MODE" || exit 1
stage windows_audiophile $PY src/build_windows.py --cohort "$MODE" --turn-model audiophile || exit 1
for e in exp1 exp2 exp3 exp4 exp5 icc; do stage $e exps $e || exit 1; done
stage tables $PY src/make_main_tables.py --src "$OUT" --out "$OUT" || exit 1
stage figures $PY src/make_main_figures.py --src "$OUT" --out "$FIG" || exit 1
stage numbers_check numbers || exit 1
stage manifest $PY src/main_manifest.py manifest "$OUT" "$MODE" || exit 1
stage check checks || exit 1
echo "== all stages finished, errors: $ERRORS"
