#!/bin/bash
# Download every network asset the training code needs.
#
# Run this on a LOGIN node. Compute nodes on DRAC have no internet, so anything
# not cached here will fail at job start.
#
#   bash setup/02_download_assets.sh
#
# Fetches:
#   1. GP-MoLFormer-Uniq weights + MoLFormer-XL tokenizer  -> $HF_HOME
#   2. the sEH proxy checkpoint                            -> src/gflownet/models/cache/
#   3. TDC property oracles                                -> ./oracle/ (repo root)

set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."
source setup/env.sh

# This script is the one place that is allowed to reach the network.
export HF_HUB_OFFLINE=0
export TRANSFORMERS_OFFLINE=0

# Login nodes cap threads per user; BLAS grabbing all cores fails with
# "libgomp: Thread creation failed".
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

echo "=============================================="
echo " 1. GP-MoLFormer + tokenizer -> $HF_HOME"
echo "=============================================="
python -u - <<'PY'
from transformers import AutoModelForCausalLM, AutoTokenizer

tok = AutoTokenizer.from_pretrained(
    "ibm-research/MoLFormer-XL-both-10pct", trust_remote_code=True
)
model = AutoModelForCausalLM.from_pretrained(
    "ibm-research/GP-MoLFormer-Uniq", trust_remote_code=True
)
n = sum(p.numel() for p in model.parameters())
print(f"  ok: {n/1e6:.1f}M params, vocab {len(tok)}")
PY

echo
echo "=============================================="
echo " 2. sEH proxy checkpoint"
echo "=============================================="
# Downloads from github.com/GFNOrg/gflownet and caches under
# src/gflownet/models/cache/. Note this is a pickle from the upstream GFlowNet
# repo, loaded with pickle.load by their code -- we are trusting that artifact.
python -u - <<'PY'
from gflownet.models import bengio2021flow

model = bengio2021flow.load_original_model()
print(f"  ok: sEH proxy loaded ({sum(p.numel() for p in model.parameters())/1e6:.2f}M params)")
PY

echo
echo "=============================================="
echo " 3. TDC oracles -> ./oracle/"
echo "=============================================="
# PyTDC writes oracle files to './oracle' relative to the CWD, so training jobs
# must run from the repo root. SA and Diversity need no download.
python -u - <<'PY'
from tdc import Oracle

for name in ["SA", "QED", "JNK3", "GSK3B", "DRD2"]:
    try:
        oracle = Oracle(name=name)
        value = oracle("CCO")
        print(f"  ok: {name:7s} -> {value}")
    except Exception as exc:
        print(f"  FAILED: {name:7s} {type(exc).__name__}: {exc}")
PY

echo
echo "=============================================="
echo " done. cached sizes:"
du -sh "$HF_HOME" src/gflownet/models/cache oracle 2>/dev/null || true
echo
echo "Training jobs must be launched from the repo root so that ./oracle is found."
