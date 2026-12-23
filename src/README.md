# src/
Pipeline code. `crossed_reml.py` is the exact REML fitter for the crossed mixed model; `candor/` holds the CANDOR readers and features that other scripts import by name.
`extract_features.py`, `e2e_features.py`, `build_windows.py`: features per 250-word stretch. `study_exps.py` and `exp*.py`: Experiments 1 to 5. `followup_*.py`: the follow-up analyses behind the tables. `study_paths.py`: machine-specific paths (environment variables). `par.py`: worker count and memory guard.
Run order: `scripts/run_all.sh` (README.md in the repository root).
