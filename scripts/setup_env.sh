#!/usr/bin/env bash
# Dev environment (CPU): venv, pipeline package, default index cell, Gemma 3n E4B GGUF (Q8_0).
# Heavy files live outside the repo: ~10 GB index + ~7.4 GB model.
set -euo pipefail

ROOT=${ROOT:-/home/user}
VENV=$ROOT/venv
RUNS=$ROOT/runs
MODELS=$ROOT/models

python3 -m venv "$VENV"
"$VENV/bin/pip" install -q --upgrade pip
"$VENV/bin/pip" install -q torch --index-url https://download.pytorch.org/whl/cpu
[ -d "$ROOT/znbne/telco-retrieve" ] || git clone https://github.com/Znbne/telco-retrieve "$ROOT/znbne/telco-retrieve"
"$VENV/bin/pip" install -q -e "$ROOT/znbne/telco-retrieve[local-embed]"
"$VENV/bin/pip" install -q tiktoken pandas rank_bm25 huggingface_hub
"$VENV/bin/pip" install -q llama-cpp-python --only-binary=:all: \
  --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu

"$VENV/bin/python" - <<EOF
from huggingface_hub import snapshot_download, hf_hub_download
snapshot_download("GSMA/telco-retrieve-chunks", repo_type="dataset", local_dir="$RUNS",
    allow_patterns=["telcoretrievechallenge/fixed-grid/text_baseline/otel-0.6b/*",
                    "telcoretrievechallenge/fixed-grid/GRID_MANIFEST.json"])
hf_hub_download("ggml-org/gemma-3n-E4B-it-GGUF", "gemma-3n-E4B-it-Q8_0.gguf", local_dir="$MODELS")
EOF
echo "ok: index in $RUNS, model in $MODELS"
