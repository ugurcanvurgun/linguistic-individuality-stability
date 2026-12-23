# The Temporal Stability of Linguistic Individuality in Conversations with Strangers: code
Author: Ugurcan Vurgun, University of Pennsylvania, uvurgun@sas.upenn.edu. License: MIT (code only, see "License").

This package holds the code behind the results of the paper (master version 12). It contains no corpus data. It does contain a small **synthetic sample dataset**, so that you can run the whole pipeline in about two minutes without any corpus (see "Quick start").

## What the study asks and what the code does
The paper asks whether people sound like themselves from the first minutes of a conversation with a stranger, or only after they have talked for a while. The main data are CANDOR video calls between strangers (2,247 calls, 688 people). Podcast hosts from SPoRC are a second dataset.

The code does this:
1. It cuts each call into stretches of 250 of a person's own words and computes sixteen linguistic features per stretch (for example how often the person says "I", "um" or "yeah", and how fast they speak).
2. It fits a crossed mixed model (person, partner, conversation, stretch) by exact REML (`src/crossed_reml.py`) and splits the variation in each feature into the person, the partner, the conversation and noise.
3. It measures how closely a person's first stretches match their own pattern from other calls, compared with later stretches, minute by minute, with shuffled-order references and 95% intervals from draws of the fitted model.
4. It runs follow-up analyses and simulations with a planted answer (`src/followup_*.py`; each script starts with a docstring that states its rules), and makes the tables and figures.

The code has four layers:
1. Feature extraction and windows (`src/extract_features.py`, `src/e2e_features.py`, `src/build_windows.py`, `src/candor/`).
2. The fitter and the five experiments (`src/crossed_reml.py`, `src/study_exps.py`, `src/exp1_*.py`, `src/exp2_minutes.py`, `src/exp4_practice.py`, `src/exp5_how_much.py`).
3. Follow-up analyses (`src/followup_*.py`).
4. Figure scripts (`docs/figures/make_*.py`, `src/make_main_figures.py`).

Plan entries cited in comments (for example "17av", "16o", "12e") refer to a dated analysis plan that is not part of this package; it is available from the author on request. Each cited entry fixes a rule before the result was seen; the code states the rule it applies.

## Quick start (no corpus needed, about 2 minutes of computing)
1. Install the system library for the mixed models (macOS: `brew install suite-sparse`; Debian or Ubuntu: `sudo apt-get install libsuitesparse-dev`) and [uv](https://docs.astral.sh/uv/).
2. Install the pinned environment (Python 3.12, `uv.lock`):
   ```
   uv sync --frozen --python 3.12
   ```
   (On macOS, set `SUITESPARSE_INCLUDE_DIR=$(brew --prefix)/include/suitesparse` and `SUITESPARSE_LIBRARY_DIR=$(brew --prefix)/lib` first if the build of `scikit-sparse` does not find the library; `scripts/setup_env.sh --no-embed` does this for you.)
3. Run the demo:
   ```
   make demo
   ```
**What it does.** It runs the real scripts, in the order of `scripts/run_main.sh`, on the synthetic files in `sample_data/`: study keys, cohorts, window features (spaCy tagging, 16 CANDOR-style and 12 SPoRC-style features), the trait-state model (Experiment 1), the minutes curves with shuffles and bootstrap (Experiment 2), the podcast setting comparison (Experiment 3), practice across calls (Experiment 4), the decision study (Experiment 5), the tables and the figures. It uses 20 shuffles and 20 bootstrap draws (the paper's run uses 1,000 each) and runs inside `outputs_demo/work/`, a copy of the code with the sample data in the folder layout of a full run, so nothing else on your disk is touched.

**Where the output appears.** `outputs_demo/tables/` (51 CSV files; start with `table2_variance_shares.csv`, `exp2_summary.csv` and `table1_corpus_summary.csv`) and `outputs_demo/figures/` (7 PNG files; start with `figure1_minutes_curve.png`). `outputs_demo/stage_times.csv` lists the time of each stage, and `outputs_demo/work/logs/` holds one log per stage.

**How long.** About 95 seconds on an Apple M3 Pro laptop with 4 workers (12 CPU cores, 36 GB memory); expect 2 to 5 minutes on an ordinary laptop. Options: `.venv/bin/python src/run_demo.py --draws 5 --features i_rate,you_rate,filler_rate --workers 2` makes it smaller.

**These numbers are not the paper's.** The text is invented (it reads as nonsense on purpose), the habits of the 36 invented speakers and 24 invented hosts are planted, and the draws are few. The demo only shows that the code runs from input files to tables and figures. Every output folder holds a file `NOT_THE_PAPERS_NUMBERS.txt`.

Tests (no data needed; about 2 to 3 minutes, including the demo test):
```
OMP_NUM_THREADS=1 .venv/bin/python -m pytest -q -p no:cacheprovider
```
The suite uses simulated data and the sample data. `tests/test_crossed_reml.py` tests the fitter, `tests/test_demo.py` runs a slice of the demo, and `tests/test_w15_pretest_score.py` tests the filler pre-test scoring, including row 5 from recognizer-output files. Tests that read result tables skip when `outputs/` is absent.

## The sample data and its schema
`sample_data/` holds the synthetic input files in the exact formats the pipeline reads: CANDOR-style survey, call-mark, timed-turn and word-level recognizer tables, and SPoRC-style episode, metrics, host, show and turn tables. `scripts/make_sample_data.py` makes them (fixed seed 20260101; `make sample-data` regenerates identical files). **`docs/DATA_SCHEMA.md` lists every file, every column with type, unit and meaning, the keys that join the tables, and which columns are required.** Use it to check that your own data are in the right format.

## Environment
Python 3.12, pinned in `pyproject.toml` and `uv.lock` (`.python-version` holds 3.12). The mixed models use `scikit-sparse`, which needs the SuiteSparse system library (see Quick start). `scripts/setup_env.sh` creates `.venv` (main pipeline) and `.venv_embed` (topic-control embeddings; PyTorch must stay out of `.venv`). The audio audit (optional) needs further environments for faster-whisper and the Cohere recognizer; their packages are not in the lock (see "Audio audit").

## Full reproduction with the real corpora
**1. Obtain the data.** Neither corpus is included. Both are used under their own terms; check them before you download.
- **CANDOR** (video calls between strangers). Obtain it from its provider (Hugging Face dataset `betterup/candor-tabular`) under the CANDOR license (version 2.2 at the pinned revision). Access is gated; the license allows aggregate results only and no redistribution. The pinned revision is in `scripts/get_data.sh`. Only the tabular parts are downloaded (transcripts, turn tables, survey, documents, and the provider's raw recognizer archive).
- **SPoRC** (podcast transcripts), release 1.1, public, Hugging Face dataset `blitt/SPoRC`. The pinned revision is in `configs/study.yaml`.

`scripts/get_data.sh all` downloads both after `hf auth login` (read-only token; never store it in a file).

**2. Where to put the data.** The scripts read the layout in `docs/DATA_SCHEMA.md` under `data/` in the repository root (`data/candor/...`, `data/sporc/...`, `data/turns_cache_main/`); `get_data.sh` and `scripts/fetch_sporc_turns.py` create it. To keep the data on another disk, make `data` a symbolic link. Settings you can change: `STUDY1_CANDOR_RAW_ZIP` (path of the provider's raw recognizer archive; or the glob `candor.raw_recognizer_glob` in `configs/study.yaml`), `STUDY1_W15_DIR` (audio-audit working folder, default `data/w15`), `STUDY1_TASKS_DIR`, `STUDY1_MAX_WORKERS` (raise the worker count on a large Linux host; default is `parallel.workers` in the config), and `sporc.local_dir` in the config.

**3. Commands, in order.**
```
scripts/setup_env.sh                       # environments (pinned)
scripts/get_data.sh all                    # data (needs approved CANDOR access)
touch data/private/main_run_approved       # only after you have read the CANDOR license
scripts/run_all.sh                         # everything below, in order, resumable
```
`scripts/run_all.sh --dry-run` prints every command in order and needs no data (`make dry-run` is the same). `--groups` selects parts: `setup`, `data`, `pilot_setup`, `main`, `followups`, `topic`, `figures`, and the optional `audio`. `make all` is the default groups. Markers in `data/derived/run_state_all/` make a rerun resume; `--restart` clears them. Order inside `scripts/run_all.sh`:
1. `setup`: environments, tests.
2. `data`: downloads.
3. `pilot_setup`: `src/audit_sporc.py`, `src/build_cohorts.py` (SPoRC study keys and pilot hosts), `scripts/fetch_sporc_turns.py --from-cohort`, `src/candor/run_step2.py` (CANDOR keys, set-aside people). These write the private key maps that later stages read.
4. `main`: `scripts/run_main.sh main` (main cohort, windows, Experiments 1 to 5, tables, figures, numbers check, manifest, tests). Writes `outputs/tables/`.
5. `followups`: follow-ups S, A, D, B, C, E, G, H, I, P, Q, J, W0, R, then the W series (W1 to W9, W11a, W12, W12c, W13, W16, W17b, W18). Each step names its script and mode in `scripts/run_all.sh`.
6. `topic`: topic control (embedding environment) and W11b, then the SPoRC assent follow-up.
7. `figures`: `docs/figures/make_*.py` (each reads `outputs/tables/`).

A fresh run draws its own random study keys and its own set-aside people (`src/candor/core.py`, `src/main_cohort.py`; the keys are random by design). Numbers can therefore differ slightly from the paper; the seeds that govern shuffles and bootstraps are fixed in `configs/study.yaml` and in each script. The same holds for the demo.

**4. Expected run time and hardware.** Measured on a 6-worker machine unless stated:
| Part | Time |
|---|---|
| Tests | about 2 to 3 minutes |
| Demo on the sample data | about 2 minutes |
| Setup stage (keys, pilot cohorts; CANDOR step 2 about 70 s) | about 3 minutes |
| Main run (Experiments 1 to 5, tables, figures) | about 3.4 hours (12,337 s) |
| Follow-up A | about 3.2 hours (11,434 s) |
| Follow-ups B, D, E | about 1.2 hours, 15 minutes, 1 second (B: 2,862 s and 1,259 s; D: 927 s) |
| Topic control | about 2.1 hours of model fitting plus 0.35 hours of embedding |
| W series | 25.1 hours at the planned rate, 76.3 hours at the measured rate on a 44-core Linux server (W1 and W2 are about 90% of it) |
| Audio audit (optional) | download 0.6 to 2.2 hours and Whisper 4.5 to 22.7 hours on a GPU (planned estimates, not measured end to end) |

Hardware: 6 performance cores and at least 16 GB of memory for the main run; the W series was run on a 44-core Linux server. On a 6-worker machine expect several days for the W series. A reviewer who wants to check the method, not the full run, can run the demo, the tests and the planted-answer checks (`followup_a.py a`, `followup_b.py check`, `followup_w1.py validate`), which use simulated data.

## Paper table or figure to script and output

Tables are named as in version 12 of the paper (main text, appendix "D", supplement "S"). Outputs go to `outputs/tables/` (E) or `outputs/tables/followups/` (F). No result table or figure is included: only the code is released. The sample-data demo writes tables and figures with the same file names to `outputs_demo/`; their numbers are not the paper's.

| Item in the paper | Script(s) | Output |
|---|---|---|
| Table 1 (16 features) | `src/make_main_tables.py` (feature registry in `src/extract_features.py`, `src/e2e_features.py`) | E `table2_features.csv` |
| Table 2 (people differ; rate r 0.89, profile 0.66) | `src/followup_e.py`, `src/followup_e_pairs.py`, `src/followup_e_profiles.py` | F `followup_E_people_differ.csv`, `followup_E_call_pairs.csv` (person level), `followup_E_profile_similarity.csv` |
| Section 3 counts (2,247 calls, 688 people) | `src/main_cohort.py`, `src/make_main_tables.py` | E `cohort_flow.csv`, `table1_corpus_summary.csv` |
| Table 3 (rises and falls) | `src/followup_w4.py` (plus the stored shuffles of follow-up G); "fall p": `src/followup_v11_rise_fall_p.py` | F `followup_W4_ratio_contrast.csv`, `followup_v11_rise_fall_p.csv` |
| Table 3a, Tables D1 and D2 | `src/followup_w4.py`, `src/followup_w11a.py` | F `followup_W4_ratio_contrast.csv`, `followup_W4_series.csv`, `followup_W11a_table.csv` |
| Table D3, Figure A5 | `src/followup_w4.py`, `src/followup_w11a.py`, `src/followup_v11_rise_fall_p.py` (fall p); figure `docs/figures/make_appendix_by_feature.py` | F `followup_W4_ratio_contrast.csv`, `followup_W11a_table.csv`, `followup_v11_rise_fall_p.csv` |
| Table 4, Figure 5 (podcasts) | `src/study_exps.py exp3`, `src/followup_assent_sporc.py`, `src/followup_e.py`; figure `docs/figures/make_fig4_replication.py` | E `exp3_curves.csv`, `exp3_summary.csv`, `exp3_candor_aligned_curves.csv`, `exp3_notes.csv`; F `followup_assent_sporc_E.csv`, `followup_assent_sporc_exp3_curves.csv`, `followup_E_people_differ.csv` |
| Table 5 (H1 to H4) | `src/study_exps.py exp1, exp2`, `src/make_main_tables.py` | E `exp1_h1_families.csv`, `exp2_summary.csv` |
| Figure 1 (concept), Figure 2 (pipeline) | `docs/figures/make_fig2_setup.py`, `docs/figures/make_fig_pipeline.py` | none (no data) |
| Figure 3 (a: people differ; b: match over the call) | `docs/figures/make_fig1_hero.py` | F `followup_E_call_pairs.csv`, `followup_E_people_differ.csv`, `followup_W4_series.csv`, `followup_W4_ratio_contrast.csv` |
| Figure 4 (shares) | `docs/figures/make_fig3_shares.py`; `src/study_exps.py exp1` | E `table2_variance_shares.csv`, `exp1_trait_state.csv` |
| Shares and Section 7 (500 and 250 words; topic components) | `src/study_exps.py exp1`, `src/followup_w16.py`, `src/followup_topic.py` | E `exp1_trait_state.csv`, `exp1_trait_state_words1000.csv`; F `followup_W16_shares.csv`, `followup_topic_exp1.csv` |
| Appendix A and C: recovery, intervals, shuffle levels (Table C1 and others) | `src/followup_a.py`, `src/followup_b.py`, `src/followup_w1.py`, `src/followup_w2.py`, `src/followup_w12.py`, `src/followup_w12c.py`, `src/followup_w17b.py`, `src/followup_w18.py` | F `followup_A_smallest_rise.csv`, `followup_B_check.csv`, `followup_B_real_split.csv`, `followup_W1_choice.csv`, `followup_W1_summary.csv`, `followup_W2_summary.csv`, `followup_W2_choice.csv`, `followup_W1_s8_s11_summary.csv`, `followup_W12_level.csv`, `followup_W12c_level.csv`, `followup_W17b_level.csv`, `followup_W17b_shuffled_line.csv`, `followup_W18a_practice.csv`, `followup_W18b_shares.csv` |
| Appendix B: fit counts, manifest | `src/main_manifest.py`, `scripts/run_main.sh` | E `run_manifest.json`, `stage_times.csv` |
| Tables D4, S6, S7 (reliability) | `src/followup_j.py`, `src/followup_w8.py`, `src/study_exps.py exp5` | F `followup_J_reliability_grid.csv`, `followup_W8_reliability.csv`, `followup_W8_paired.csv`; E `exp5_how_much.csv` |
| Table D5 (stretches and people) | `src/make_main_tables.py`, `src/followup_w0.py` | E `table2_features.csv`; F `followup_W0_*.csv` |
| Table D7a (W3) | `src/followup_w3.py` | F `followup_W3_series.csv` |
| Table D7b (W13) | `src/followup_w13.py` | F `followup_W13_gains.csv` |
| Table D7c (W16) | `src/followup_w16.py` | F `followup_W16_shares.csv` |
| Table D7d (audio audit) | `src/followup_w15_step1.py`, `followup_w15_step2.py`, `followup_w15_fetch.py`, `followup_w15_run.py`, `followup_w15_compare.py` | F `followup_W15_agreement.csv`, `followup_W15_representativeness.csv` |
| Table D7e (designs) | `src/followup_w5.py`, `followup_w9.py`, `followup_w11b_fit.py`, `followup_w18.py`, `followup_w7.py` | F `followup_W5_target_call_summary.csv`, `followup_W9_filtered_compare.csv`, `followup_W11b_compare_v4.csv`, `followup_W18a_practice.csv`, `followup_W7_gain_contrast.csv` |
| Tables S1 | `src/followup_g.py`, `src/followup_h.py` | F `followup_G_ratio_contrast.csv`, `followup_H_ratio_contrast.csv` |
| Table S2 | `src/followup_p.py` | F `followup_P_bin0_description.csv` |
| Table S3 | `src/followup_w6.py` (reads the output of `src/followup_r.py`) | F `followup_W6_stretch_summaries.csv`, `followup_W6_stretch_heterogeneity.csv` |
| Tables S4 and S5 | `src/followup_w5.py` | F `followup_W5_boundary_shares.csv`, `followup_W5_target_call_summary.csv` |
| Table S8 (filler pre-test) | `src/followup_w15_pretest.py` (modes `build`, `whisper`, `cohere`, `import-words`, `score`) | F `followup_W15_pretest.csv`. Rows 1 to 4 (Whisper default and filler prompt, Cohere verbatim and clean) are computed here. Row 5, a commercial cloud speech recognizer, is computed from that recognizer's output files (see "Table S8, row 5") |
| Table S9 | `src/followup_w11a.py` | F `followup_W11a_table.csv` |
| Figure S1 (planted build-up) | `src/followup_i.py`; figure `docs/figures/make_appendix_planted.py` | F `followup_I_observed_vs_expected.csv` |
| Weight split per minute (claim in Section 5) | `src/followup_b.py` | F `followup_B_check.csv`, `followup_B_real_split.csv` |
| Gains and contrasts (W13, W7) | `src/followup_w13.py`, `src/followup_w7.py` | F `followup_W13_gains.csv`, `followup_W7_gain_contrast.csv`, `followup_W7_mse_by_bin.csv` |

Figure scripts also exist for earlier-version appendix figures (`make_appendix_diversity.py`, `make_appendix_figures.py`); they are not used for version 12 and `make_appendix_figures.py` reads pilot outputs that are not part of the package.

Step 1 and Step 2 (`followup_w15_step1.py`, `followup_w15_step2.py`) select the audit sample from the transcripts and write selection lists under `STUDY1_W15_DIR`. `followup_w15_fetch.py` downloads the audio members it needs. `followup_w15_run.py clips|whisper|cohere|features` cuts clips and runs the recognizers; run `whisper` in an environment with faster-whisper, `cohere` and `clips` in one with the Cohere recognizer (model revisions are pinned in the scripts). Set `PY_WHISPER` and `PY_COHERE` to those interpreters for `run_all.sh --groups audio`. Copy `data/audio_candor/w15_features.csv` into `STUDY1_W15_DIR` before `followup_w15_compare.py`. The audio and recognizer text stay on that machine (CANDOR license).

## Table S8, row 5 (a commercial cloud speech recognizer)
Table S8 compares speech recognizers on filler words. Rows 1 to 4 (Whisper default and filler prompt, Cohere verbatim and clean) are computed by `src/followup_w15_pretest.py` (`build`, `whisper`, `cohere`, `score`). Row 5 is a commercial cloud speech recognizer. **The package does not contain the code that calls that service.** The scoring code reads the recognizer's output from files, so anyone with access to any recognizer can produce row 5:
1. Run `src/followup_w15_pretest.py build` (it writes the 40 audio units, `u00.wav` to `u39.wav`, under `data/w15_pretest/units/`).
2. Run your recognizer on each unit, with word start and end times, and write one file `<unit>.json` per unit in this format (also in `docs/DATA_SCHEMA.md`):
   ```
   {"unit": "u00", "words": [{"word": "um", "start": 0.12, "end": 0.40}, {"word": "so", "start": 0.55, "end": 0.71}]}
   ```
   `word` is the recognized word (keep fillers), `start` and `end` are seconds from the start of the unit, with `0 <= start <= end`.
3. `src/followup_w15_pretest.py import-words --dir <folder with the json files>` stores them as system `Cloud`; `src/followup_w15_pretest.py score` writes `followup_W15_pretest.csv` with the `Cloud` row next to the other four.
The filler reference of the pre-test (`C-verbatim`) is chosen among the systems that also run on CANDOR (`W-default`, `W-prompt`, `C-verbatim`); the `Cloud` row is reported but is not a candidate, so rows 1 to 4 and the reference do not depend on it (`tests/test_w15_pretest_score.py`).

## Audio audit (optional group `audio`)

Step 1 and Step 2 (`followup_w15_step1.py`, `followup_w15_step2.py`) select the audit sample from the transcripts and write selection lists under `STUDY1_W15_DIR`. `followup_w15_fetch.py` downloads the audio members it needs. `followup_w15_run.py clips|whisper|cohere|features` cuts clips and runs the recognizers; run `whisper` in an environment with faster-whisper, `cohere` and `clips` in one with the Cohere recognizer (model revisions are pinned in the scripts). Set `PY_WHISPER` and `PY_COHERE` to those interpreters for `run_all.sh --groups audio`. Copy `data/audio_candor/w15_features.csv` into `STUDY1_W15_DIR` before `followup_w15_compare.py`. The audio and recognizer text stay on that machine (CANDOR license).

## Not included
- **The corpora** and every file derived from them at person, host, call or stretch level. No output table or figure image is in the package.
- **The dated analysis plan** (and the paper text). It is available from the author on request; plan entry numbers in comments cannot be looked up here.
- **The call to the commercial cloud recognizer** in row 5 of Table S8. Only the scoring of its output files is included (see above).
- Pilot-stage analysis code that no result of version 12 uses.

## Known gaps
- Table 3 "fall p" and the fall-p part of Table D3 / Figure A5 are produced by `src/followup_v11_rise_fall_p.py` from stored shuffles of follow-up G.
- `followup_W1_s8_s11_summary.csv` comes from `followup_w1.py summarize --settings 0 3 8 11 --out <dir>`, with the files renamed afterwards; `scripts/run_all.sh` runs only the default `summarize`.
- A fresh run draws new random keys and set-aside people (see above).
- The demo skips the Audiophile sensitivity (it needs a second transcript table that the sample does not have).

## License
MIT for the code (`LICENSE`, copyright 2026 Ugurcan Vurgun). The license covers the code only. The corpora are not included and each stays under its own license: CANDOR from its provider under the CANDOR license; SPoRC release 1.1, public, under its own terms. The files in `sample_data/` are synthetic and are released with the code under the same MIT license.

## Troubleshooting
| Problem | Remedy |
|---|---|
| `uv sync` fails while building `scikit-sparse` ("cholmod.h not found") | Install SuiteSparse (see Quick start) and set `SUITESPARSE_INCLUDE_DIR` and `SUITESPARSE_LIBRARY_DIR`, or run `scripts/setup_env.sh --no-embed`. |
| `ImportError` for `sksparse`, or the program aborts with an OpenMP message | Do not install PyTorch into `.venv`; use `.venv_embed` for the topic step. Run with `OMP_NUM_THREADS=1`. |
| `make demo`: `.venv/bin/python: No such file` | Run `uv sync --frozen --python 3.12` first. |
| A demo stage fails | The message names the stage and the log in `outputs_demo/work/logs/`. Remove `outputs_demo/` and rerun. |
| The demo or a run seems to hang | The scripts pause while free memory is below `parallel.min_free_gb` in `configs/study.yaml` (the demo sets it to 0). Close other programs or lower it. |
| `expected exactly one raw recognizer archive ... found 0` | Put the provider's raw recognizer zip where `candor.raw_recognizer_glob` points, or set `STUDY1_CANDOR_RAW_ZIP`. |
| `refused: --cohort main is run only by scripts/run_main.sh` | By design. Use `scripts/run_main.sh main`, after `touch data/private/main_run_approved`. |
| `REMOVALS.md lists a removal` | The CANDOR provider listed a removal; handle it under the CANDOR license before running. |
| Hugging Face download refused (401 or 403) | `hf auth login` with a read-only token and an account that has access to the gated CANDOR dataset. |
| Numbers differ slightly from the paper or from an earlier run | Study keys are random by design (see above). Seeds for shuffles and bootstraps are fixed. |
| Table S8 row 5 is missing | Row 5 needs recognizer-output files (see "Table S8, row 5"); without them `score` writes four rows. |
