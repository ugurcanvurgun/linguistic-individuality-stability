#!/usr/bin/env bash
# Create both Python environments for Study 1. Run from anywhere; works on macOS and Linux.
#   .venv         main pipeline (pinned by uv.lock; needs the SuiteSparse system library for scikit-sparse)
#   .venv_embed   topic-control embeddings (follow-up 12d): main lock plus the optional group 'topic' (sentence-transformers, PyTorch). Separate because
#                 PyTorch and scikit-sparse each load their own OpenMP runtime and abort when both are imported (thinc imports PyTorch when it is installed)
# Usage: scripts/setup_env.sh [--no-embed]
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

command -v uv >/dev/null || { echo "uv is required: https://docs.astral.sh/uv/getting-started/installation/"; exit 1; }

echo "== SuiteSparse (system library for the full mixed models: CHOLMOD via scikit-sparse, built from source) =="
if [[ "$(uname)" == "Darwin" ]]; then
  command -v brew >/dev/null || { echo "Homebrew is required on macOS: https://brew.sh"; exit 1; }
  brew list --versions suite-sparse >/dev/null || brew install suite-sparse   # tested with 7.14.1
  BREW="$(brew --prefix)"
  export SUITESPARSE_INCLUDE_DIR="$BREW/include/suitesparse" SUITESPARSE_LIBRARY_DIR="$BREW/lib"
  export CPATH="$BREW/include/suitesparse:${CPATH:-}" LIBRARY_PATH="$BREW/lib:${LIBRARY_PATH:-}"
else
  echo "Linux: install SuiteSparse first, e.g. 'sudo apt-get install libsuitesparse-dev'"
fi
echo "== main environment (.venv) =="
uv python install 3.12 >/dev/null
uv sync --frozen --python 3.12
.venv/bin/python -c "import polars, spacy, statsmodels, scipy, sksparse.cholmod; print('main env ok, spaCy', spacy.__version__)"

if [[ "${1:-}" != "--no-embed" ]]; then
  echo "== embedding environment (.venv_embed, follow-up 12d; run src/followup_topic_embed.py with it) =="
  UV_PROJECT_ENVIRONMENT=.venv_embed uv sync --frozen --python 3.12 --extra topic
fi
echo "== Hugging Face login =="
if hf auth whoami >/dev/null 2>&1; then hf auth whoami | head -2; else echo "Not logged in: run 'hf auth login' (read-only token). Never paste the token into a file or chat."; fi
