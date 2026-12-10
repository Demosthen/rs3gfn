#!/bin/bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."
ENV_NAME="${AIZYNTH_ENV_NAME:-aizynth}"
CONDA_BASE="${CONDA_BASE:-$HOME/miniconda3}"

if [ -d "$CONDA_BASE/envs/$ENV_NAME" ]; then
    echo "!! $CONDA_BASE/envs/$ENV_NAME exists. Remove it, or set AIZYNTH_ENV_NAME=<other>." >&2
    exit 1
fi

source "$CONDA_BASE/etc/profile.d/conda.sh"
conda create -y -n "$ENV_NAME" python=3.10
conda activate "$ENV_NAME"

pip install --upgrade pip wheel
pip install "setuptools<81"
pip install "rdkit==2023.9.5" "networkx<3" "numpy<2"
pip install aizynthfinder

python -c "import aizynthfinder, rdkit, networkx, numpy; from importlib.metadata import version; print('ok', version('aizynthfinder'), rdkit.__version__, networkx.__version__, numpy.__version__)"

echo
echo "== created $CONDA_BASE/envs/$ENV_NAME =="
