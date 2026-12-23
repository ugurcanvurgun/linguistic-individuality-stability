"""Demo helper (run inside the demo work folder by src/run_demo.py): writes the small private files that the full pipeline's setup stage writes.
For the sample data: the study keys of the CANDOR-style speakers and calls (random, as in the full run), an empty set-aside list (the demo has no
pilot people) and header-only key map and show-exclusion files for the SPoRC-style cohort (src/main_cohort.py fills the key map)."""
from __future__ import annotations
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "candor"))
import core  # noqa: E402
import run_step2 as s2  # noqa: E402
def main():
    priv = ROOT / "data/private"
    priv.mkdir(parents=True, exist_ok=True)
    surv, _, _ = s2.load()
    s2.ingest_keys(surv)
    (priv / "candor_pilot_set_aside.csv").write_text("corpus_user_id\n")
    (priv / "pilot_exclusion_list.csv").write_text("show_key\n")
    (priv / "key_map.csv").write_text("kind,study_key,corpus_id,host_name_normalized\n")
    print(f"keys written for {surv['user_id'].n_unique()} speakers and {surv['conversation_id'].n_unique()} calls")
if __name__ == "__main__":
    main()
