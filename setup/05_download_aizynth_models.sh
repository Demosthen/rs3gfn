#!/bin/bash
# Download AiZynthFinder's public USPTO models and stock.
#
#   bash setup/05_download_aizynth_models.sh
#
# Login node only: compute nodes have no internet.
#
# Fetches the retrosynthesis expansion policy trained on USPTO reactions
# (Lowe 2017), the template library, and the ZINC stock. This is the
# independent synthesizability check the paper reports as "AiZynthFinder
# Success" -- the metric behind its strongest claim (99% for S3-GFN vs 72%
# for SynFlowNet).
#
# Note this is a DIFFERENT definition of synthesizable from the one used
# during training: USPTO-derived templates and ZINC stock, rather than the
# 105 curated templates and Enamine/ZINCFrag building blocks. That difference
# is exactly the point -- it is why reaction-based methods that are
# synthesizable by construction still score only ~72% here.

set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

module --force purge
module load StdEnv/2023 gcc/12.3 python/3.11.5 rdkit/2023.09.5 arrow/17.0.0
source "${AIZYNTH_VENV:-$HOME/venvs/aizynth}/bin/activate"

# Models live in /project: they are large and /home has a file quota.
DATA_DIR="${AIZYNTH_DATA:-/project/def-bangliu/$USER/aizynth_data}"
mkdir -p "$DATA_DIR"

echo "== downloading into $DATA_DIR"
download_public_data "$DATA_DIR"

echo
echo "== contents"
ls -la "$DATA_DIR"
du -sh "$DATA_DIR"

CONFIG="$DATA_DIR/config.yml"
if [ -f "$CONFIG" ]; then
    echo
    echo "== config.yml"
    cat "$CONFIG"
    echo
    echo "Use it with:"
    echo "  python repro/08_aizynth_eval.py --config $CONFIG --smiles-file <file>"
else
    echo "!! no config.yml produced; check the output above" >&2
    exit 1
fi
