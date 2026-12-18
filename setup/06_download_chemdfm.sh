#!/bin/bash
# Download ChemDFM-R-14B into $HF_HOME. Login node only.
#
#   bash setup/06_download_chemdfm.sh

set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."
source setup/env.sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1   # login nodes cap threads per user

HF_HUB_OFFLINE=0 python -u - <<'PY'
from huggingface_hub import snapshot_download

# *.jinja holds the chat template. Without it the prompt format is wrong.
print("snapshot:", snapshot_download("OpenDFM/ChemDFM-R-14B", allow_patterns=[
    "*.json", "*.safetensors", "*.txt", "*.model", "*.jinja"]))
PY

echo
echo "checking it loads offline"
python -u - <<'PY'
from transformers import AutoTokenizer
from transformers.utils import cached_file

MODEL = "OpenDFM/ChemDFM-R-14B"
tok = AutoTokenizer.from_pretrained(MODEL, use_fast=False)
template = open(cached_file(MODEL, "chat_template.jinja")).read()
print("tokenizer:", type(tok).__name__, "vocab", len(tok))
print("chat template:", len(template), "chars")
PY
