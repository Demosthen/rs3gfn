#!/bin/bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."
source setup/env_mila.sh

export HF_HUB_OFFLINE=0
export TRANSFORMERS_OFFLINE=0

echo "== 1/3  GP-MoLFormer + MoLFormer-XL tokenizer -> $HF_HOME"
python - <<'PYEOF'
from transformers import AutoModelForCausalLM, AutoTokenizer
AutoTokenizer.from_pretrained("ibm-research/MoLFormer-XL-both-10pct", trust_remote_code=True)
AutoModelForCausalLM.from_pretrained("ibm-research/GP-MoLFormer-Uniq", trust_remote_code=True)
print("ok")
PYEOF

echo "== 2/3  sEH proxy"
python - <<'PYEOF'
from gflownet.models import bengio2021flow
bengio2021flow.load_original_model()
print("ok")
PYEOF

echo "== 3/3  PyTDC oracles -> $TDC_CACHE"
python - <<'PYEOF'
from tdc import Oracle
Oracle(name="QED")
Oracle(name="SA")
print("ok")
PYEOF

echo
du -sh "$HF_HOME" "$TDC_CACHE" src/gflownet/models/cache 2>/dev/null || true
echo "== assets downloaded =="
