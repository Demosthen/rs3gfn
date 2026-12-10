#!/bin/bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."
ENV_NAME="${ENV_NAME:-rs3gfn}"
PYTHON_VERSION="${PYTHON_VERSION:-3.10}"
CONDA_BASE="${CONDA_BASE:-$HOME/miniconda3}"

if [ -d "$CONDA_BASE/envs/$ENV_NAME" ]; then
    echo "!! $CONDA_BASE/envs/$ENV_NAME exists. Remove it, or set ENV_NAME=<other>." >&2
    exit 1
fi

source "$CONDA_BASE/etc/profile.d/conda.sh"
conda create -y -n "$ENV_NAME" "python=$PYTHON_VERSION"
conda activate "$ENV_NAME"

pip install --upgrade pip wheel
pip install "setuptools<81"
pip install -r requirements.txt
pip install -e .

python - <<'PYEOF'
import importlib
for m in ("torch", "torch_geometric", "torch_scatter", "torch_sparse",
          "rdkit", "transformers", "tdc", "wandb"):
    try:
        importlib.import_module(m)
        print(f"  ok   {m}")
    except Exception as exc:
        print(f"  FAIL {m}: {type(exc).__name__}: {exc}")
PYEOF

echo
echo "== created $CONDA_BASE/envs/$ENV_NAME =="
