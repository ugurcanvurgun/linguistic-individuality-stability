#!/usr/bin/env bash
# Download the pinned public data Study 1 needs. Metadata and transcripts only; never audio or video.
#   SPoRC  (blitt/SPoRC, revision from configs/study.yaml): READMEs, manifest and metadata tables (~0.3 GB).
#          Turn text for selected shows is fetched later by scripts/fetch_sporc_turns.py.
#   CANDOR (betterup/candor-tabular, pinned revision below): transcripts, turn tables, survey, docs (~0.4 GB).
#          Requires an approved Hugging Face account and acceptance of the CANDOR licence v2.2.
#          This script never downloads betterup/candor-raw or betterup/candor-processed. The optional audio check
#          (src/followup_w15_fetch.py, W15) reads only the .mp3 and small .json members of candor-processed and
#          needs separate access to that repository.
# Usage: scripts/get_data.sh [sporc|candor|all]      (DRY=1 scripts/get_data.sh all  lists files without downloading)
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
WHAT="${1:-all}"

SPORC_REV="$(.venv/bin/python -c "import yaml;print(yaml.safe_load(open('configs/study.yaml'))['sporc']['revision'])")"
CANDOR_REV="e8f875b09d8172124d82f0aed49961783adb9b00"   # head of main with v1.1 content and licence v2.2

hf auth whoami >/dev/null 2>&1 || { echo "Run 'hf auth login' first."; exit 1; }

if [[ "$WHAT" == "sporc" || "$WHAT" == "all" ]]; then
  echo "== SPoRC metadata @ $SPORC_REV =="
  inc=(); for pat in "manifest.json" "*/README.md" "metadata/*.parquet" "metadata/README.md"; do inc+=(--include "$pat"); done
  hf download blitt/SPoRC --repo-type dataset --revision "$SPORC_REV" --local-dir data/sporc "${inc[@]}" ${DRY:+--dry-run}
fi

if [[ "$WHAT" == "candor" || "$WHAT" == "all" ]]; then
  echo "== CANDOR tabular @ $CANDOR_REV =="
  inc=(); for pat in "LICENSE" "README.md" "REMOVALS.md" "manifest.yaml" \
      "docs/data_dictionary/*" "annotations/qualitative_review/*" "features/quality/*" \
      "surveys/survey.parquet" "surveys/survey_changes.parquet" \
      "transcripts/transcript_natural_turn.parquet" "transcripts/transcript_audiophile.parquet" \
      "transcripts/*_raw/*"; do inc+=(--include "$pat"); done
  hf download betterup/candor-tabular --repo-type dataset --revision "$CANDOR_REV" --local-dir data/candor "${inc[@]}" ${DRY:+--dry-run}
  echo "Check data/candor/REMOVALS.md: removed material must be deleted within 30 days (licence clause 8)."
fi
du -sh data/sporc data/candor 2>/dev/null || true
