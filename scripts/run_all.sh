#!/usr/bin/env bash
# Run the whole Study 1 pipeline in order. Resumable: each step writes a marker data/derived/run_state_all/<step>.done.
#   scripts/run_all.sh [--dry-run] [--restart] [--groups g1,g2,...]
# Groups (default: setup,data,pilot_setup,main,followups,topic,figures; "audio" is optional and off by default):
#   setup        environments (scripts/setup_env.sh) and the tests
#   data         scripts/get_data.sh all (needs approved CANDOR access and 'hf auth login')
#   pilot_setup  key maps, pilot cohorts and set-aside people (a fresh run draws its own random keys)
#   main         scripts/run_main.sh main (needs data/private/main_run_approved, see README)
#   followups    the follow-up analyses behind the tables of the paper, in dependency order
#   topic        topic-control follow-ups (embedding environment) and the SPoRC assent follow-up
#   figures      docs/figures/make_*.py
#   audio        optional audio audit (W15) and its public pre-test; needs GPU environments and the provider's audio
# --dry-run prints every command without running it and needs no data.
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; cd "$ROOT"
DRY=0; RESTART=0; GROUPS_SEL="setup,data,pilot_setup,main,followups,topic,figures"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run) DRY=1; shift;; --restart) RESTART=1; shift;; --groups) GROUPS_SEL="$2"; shift 2;;
    *) echo "unknown argument: $1"; exit 2;;
  esac
done
PY=.venv/bin/python; PYE=.venv_embed/bin/python
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
# STUDY1_MAX_WORKERS (optional) raises the worker count above the configured default on a large Linux host (src/par.py)
STATE="data/derived/run_state_all"
[[ $DRY -eq 0 ]] && mkdir -p "$STATE"
[[ $RESTART -eq 1 && $DRY -eq 0 ]] && rm -f "$STATE"/*.done
want() { [[ ",$GROUPS_SEL," == *",$1,"* ]]; }
step() {   # step NAME command...
  local name="$1"; shift
  if [[ $DRY -eq 1 ]]; then echo "== $name: $*"; return 0; fi
  if [[ -f "$STATE/$name.done" ]]; then echo "== $name: done earlier, skipped"; return 0; fi
  echo "== $name: $(date '+%H:%M:%S')"
  "$@"; local rc=$?
  if [[ $rc -ne 0 ]]; then echo "== $name FAILED (exit $rc)"; exit $rc; fi
  touch "$STATE/$name.done"
}
main_run() { export STUDY1_MAIN_RUN=1; "$@"; }
fu() { local name="$1"; shift; step "$name" main_run $PY "$@"; }      # follow-up step with the main-cohort switch

if want setup; then
  step setup_env scripts/setup_env.sh
  step tests $PY -m pytest -q -p no:cacheprovider
fi
if want data; then step get_data scripts/get_data.sh all; fi
if want pilot_setup; then
  step audit_sporc $PY src/audit_sporc.py
  if [[ $DRY -eq 1 || ! -f data/private/key_map.csv ]]; then step build_cohorts $PY src/build_cohorts.py; fi
  step sporc_pilot_turns $PY scripts/fetch_sporc_turns.py --from-cohort
  step candor_step2 $PY src/candor/run_step2.py
fi
if want main; then step main_run scripts/run_main.sh main; fi
if want followups; then
  fu s            src/followup_s.py
  fu a_a          src/followup_a.py a
  fu a_d          src/followup_a.py d
  step d_build    $PY src/followup_d.py build
  fu d_run        src/followup_d.py run
  fu b_check      src/followup_b.py check
  fu b_real       src/followup_b.py real
  fu c            src/followup_c.py
  fu e            src/followup_e.py
  fu e_pairs      src/followup_e_pairs.py
  fu e_profiles   src/followup_e_profiles.py
  fu g_validate   src/followup_g.py validate
  fu g_run        src/followup_g.py run --versions 0 1 2 3 4
  fu g_exact      src/followup_g.py exact
  fu h_run        src/followup_h.py run
  fu i_variances  src/followup_i.py variances
  fu i_run        src/followup_i.py run
  fu p_validate   src/followup_p.py validate
  fu p_run        src/followup_p.py run
  fu q_validate   src/followup_q.py validate
  fu q_run        src/followup_q.py run
  fu j_all        src/followup_j.py all              # validates against Experiment 1 first; exits 3 on failure
  fu w0           src/followup_w0.py
  fu r            src/followup_r.py
  fu w1_validate  src/followup_w1.py validate
  fu w1_run       src/followup_w1.py run             # settings 0 to 11 (8 and 11 are the W17c and ramp settings)
  fu w1_truth     src/followup_w1.py truth
  fu w1_summarize src/followup_w1.py summarize
  fu w2_validate  src/followup_w2.py validate
  fu w2_run       src/followup_w2.py run
  fu w2_truth     src/followup_w2.py truth
  fu w2_summarize src/followup_w2.py summarize
  fu w4_validate  src/followup_w4.py validate
  fu w4_run       src/followup_w4.py run
  fu w4_summarize src/followup_w4.py summarize
  fu v11_fall_p   src/followup_v11_rise_fall_p.py
  fu w3_test      src/followup_w3.py test
  fu w3_run       src/followup_w3.py run
  fu w3_summarize src/followup_w3.py summarize
  fu w5           src/followup_w5.py
  fu w6           src/followup_w6.py
  fu w7           src/followup_w7.py
  fu w8           src/followup_w8.py
  fu w12          src/followup_w12.py
  fu w12c_means   src/followup_w12c.py means
  fu w12c_run     src/followup_w12c.py run
  fu w12c_summ    src/followup_w12c.py summarize
  fu w17b_test    src/followup_w17b.py test
  fu w17b_run     src/followup_w17b.py run
  fu w17b_summ    src/followup_w17b.py summarize
  fu w9_build     src/followup_w9.py build
  fu w9_describe  src/followup_w9.py describe
  fu w9_filter    src/followup_w9.py filter
  fu w9_run       src/followup_w9.py run
  fu w9_summ      src/followup_w9.py summarize
  fu w13_validate src/followup_w13.py validate
  fu w13_run      src/followup_w13.py run
  fu w13_planted  src/followup_w13.py planted
  fu w13_summ     src/followup_w13.py summarize
  fu w16          src/followup_w16.py
  fu w18_validate src/followup_w18.py validate
  fu w18_run_a    src/followup_w18.py run_a
  fu w18_run_b    src/followup_w18.py run_b
  fu w18_summ     src/followup_w18.py summarize
  fu w11a         src/followup_w11a.py
  # Table 3 "fall p" (outputs/tables/followups/followup_v11_rise_fall_p.csv) was computed from the stored G0 and G4 shuffles
  # with p = (1 + #{shuffled rise <= observed}) / 1001, times 16. No script for it is included (see README, known gaps).
  [[ $DRY -eq 1 ]] && echo "== note: followup_v11_rise_fall_p.csv has no script in this package (README, known gaps)"
fi
if want topic; then
  step topic_embed_pilot main_run $PYE src/followup_topic_embed.py embed --cohort pilot
  step topic_pca         main_run $PYE src/followup_topic_embed.py pca
  step topic_embed_main  main_run $PYE src/followup_topic_embed.py embed --cohort main
  step topic_scores      main_run $PYE src/followup_topic_embed.py scores --cohort main
  fu topic_run      src/followup_topic.py run --cohort main
  fu topic_tables   src/followup_topic.py tables
  fu topic_manifest src/followup_topic.py manifest
  step w11b_validate main_run $PYE src/followup_w11b.py validate
  step w11b_embed    main_run $PYE src/followup_w11b.py embed
  step w11b_pca      main_run $PYE src/followup_w11b.py pca
  fu w11b_fit       src/followup_w11b_fit.py
  fu assent_build   src/followup_assent_sporc.py build
  fu assent_run     src/followup_assent_sporc.py run
  fu assent_tables  src/followup_assent_sporc.py tables
  fu assent_manifest src/followup_assent_sporc.py manifest
fi
if want figures; then
  for f in make_fig2_setup make_fig_pipeline make_fig1_hero make_fig3_shares make_fig4_replication make_appendix_by_feature make_appendix_planted; do
    step "fig_$f" $PY "docs/figures/$f.py"
  done
fi
if want audio; then
  # Whisper and Cohere steps run in their own GPU environments (set PY_WHISPER and PY_COHERE to those interpreters); see README.
  PYW="${PY_WHISPER:-$PY}"; PYC="${PY_COHERE:-$PY}"
  fu w15_step1   src/followup_w15_step1.py
  fu w15_step2   src/followup_w15_step2.py
  step w15_fetch $PYW src/followup_w15_fetch.py
  step w15_clips   $PYC src/followup_w15_run.py clips
  step w15_whisper $PYW src/followup_w15_run.py whisper
  step w15_cohere  $PYC src/followup_w15_run.py cohere
  step w15_features $PY src/followup_w15_run.py features
  [[ $DRY -eq 1 ]] || echo "copy data/audio_candor/w15_features.csv into \${STUDY1_W15_DIR:-data/w15}/ before the next step"
  fu w15_compare src/followup_w15_compare.py
  step w15_pre_build   $PYC src/followup_w15_pretest.py build
  step w15_pre_whisper $PYW src/followup_w15_pretest.py whisper
  step w15_pre_cohere  $PYC src/followup_w15_pretest.py cohere
  step w15_pre_score   $PY src/followup_w15_pretest.py score
fi
echo "== finished groups: $GROUPS_SEL"
