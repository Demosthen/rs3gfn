#!/bin/bash
set -euo pipefail

CONDA_BASE="${CONDA_BASE:-$HOME/miniconda3}"
ENV_NAME="${AIZYNTH_ENV_NAME:-aizynth}"
source "$CONDA_BASE/etc/profile.d/conda.sh"
conda activate "$ENV_NAME"

SCRATCH_ROOT="/network/scratch/${USER:0:1}/${USER}"
DATA_DIR="${AIZYNTH_DATA:-$SCRATCH_ROOT/aizynth_data}"
mkdir -p "$DATA_DIR"

download_public_data "$DATA_DIR"

echo
echo "config: $DATA_DIR/config.yml"
du -sh "$DATA_DIR"
echo "== aizynth models downloaded =="
