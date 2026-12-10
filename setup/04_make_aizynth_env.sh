#!/bin/bash
# Build a SEPARATE environment for AiZynthFinder.
#
#   bash setup/04_make_aizynth_env.sh
#
# Creates $HOME/venvs/aizynth. Run on a login node (needs internet).
#
# WHY SEPARATE
#
# AiZynthFinder 4.4.1 pins rdkit<2024.0.0,>=2023.9.1, networkx<3.0 and
# numpy<2.0. The main s3gfn environment uses the rdkit 2024.09.6 module and
# networkx 3.x. They cannot coexist, and the main environment is the one that
# is verified against the paper, so AiZynthFinder gets its own.
#
# That is fine architecturally: AiZynthFinder is an *external* evaluation
# metric. It reads a list of SMILES and reports which ones it can find routes
# for. No need to share a process with training.
#
# rdkit comes from the module here too, so the install uses --no-deps and the
# real dependencies are listed explicitly.

set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."
VENV="${AIZYNTH_VENV:-$HOME/venvs/aizynth}"

module --force purge
# 2023.09.5 satisfies AiZynthFinder's rdkit<2024.0.0,>=2023.9.1.
# arrow provides pyarrow, which dask pulls in; like rdkit, DRAC ships it as a
# module and its pip wheel is a dummy that refuses to install.
module load StdEnv/2023 gcc/12.3 python/3.11.5 rdkit/2023.09.5 arrow/17.0.0

if [ -d "$VENV" ]; then
    echo "!! $VENV exists. Remove it or set AIZYNTH_VENV." >&2
    exit 1
fi

echo "== creating venv at $VENV"
virtualenv --no-download "$VENV"
# shellcheck disable=SC1091
source "$VENV/bin/activate"
pip install --no-index --upgrade pip wheel
pip install --no-index "setuptools<81"

echo
echo "== dependencies (rdkit deliberately excluded, it comes from the module)"
pip install \
    "numpy<2.0.0" \
    "pandas<3.0.0" \
    "networkx<3.0" \
    "onnxruntime>=1.23.0" \
    "rdchiral<2.0.0" \
    "reaction-utils<2.0.0" \
    "tables<4.0.0" \
    "deprecated<2.0.0" \
    "jinja2<4.0.0" \
    "paretoset<2.0.0" \
    "dask>=2024.4.1" \
    "tqdm<5.0.0" \
    "requests<3.0.0" \
    "pillow<13.0.0" \
    "matplotlib<4.0.0"

echo
echo "== aizynthfinder itself, without deps so pip does not fight the module"
pip install --no-deps "aizynthfinder==4.4.1"

echo
echo "== checking it imports and sees rdkit"
python - <<'PY'
import rdkit
print(f"  rdkit {rdkit.__version__}")
import numpy, networkx
print(f"  numpy {numpy.__version__}  networkx {networkx.__version__}")
from aizynthfinder.aizynthfinder import AiZynthFinder  # noqa: F401
print("  aizynthfinder imports OK")
PY

echo
echo "Next: bash setup/05_download_aizynth_models.sh"
