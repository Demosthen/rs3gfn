#!/bin/bash
# Build the s3gfn Python environment on a DRAC cluster (tested on Rorqual).
# Run on a LOGIN node: the PyPI-only packages need internet.
#
#   bash setup/01_make_env.sh
#
# Creates $HOME/venvs/s3gfn. See setup/NOTES.md for why this deviates from the
# upstream requirements.txt pins.

set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."
VENV="${VENV:-$HOME/venvs/s3gfn}"

# RDKit must be a module and must load BEFORE the venv is activated: DRAC's
# rdkit pip wheel is a dummy that errors out and tells you to use the module.
module --force purge
module load StdEnv/2023 gcc/12.3 python/3.11.5 rdkit/2024.09.6

if [ -d "$VENV" ]; then
    echo "!! $VENV exists. Remove it, or set VENV=<other path>." >&2
    exit 1
fi

echo "== creating venv at $VENV"
virtualenv --no-download "$VENV"
# shellcheck disable=SC1091
source "$VENV/bin/activate"

# PyTDC 0.4.0 imports pkg_resources, dropped in setuptools 81.
pip install --no-index --upgrade pip wheel
pip install --no-index "setuptools<81"

# ---------------------------------------------------------------------------
# From the DRAC wheelhouse (--no-index). torch is NOT pinned to the upstream
# 2.5.1: torch_sparse/scatter/cluster are only built against torch 2.9 here,
# and bengio2021flow.py (the sEH proxy) needs torch_sparse. Installing the
# geometric stack therefore pulls torch 2.9 regardless.
# ---------------------------------------------------------------------------
echo "== wheelhouse: torch + geometric stack"
pip install --no-index \
    torch \
    "torch_geometric==2.6.1" \
    "torch_scatter==2.1.2" \
    "torch_sparse==0.6.18" \
    "torch_cluster==1.6.3"
# torchvision/torchaudio are in requirements.txt but imported nowhere, and
# their wheels hard-pin torch==2.5.1. Left out on purpose.

echo "== wheelhouse: scientific stack + transformers"
# transformers 4.44.2: old enough that GP-MoLFormer's vendored
# prepare_inputs_for_generation / _reorder_cache still work, new enough to not
# fight numpy. The upstream pin of 4.32.1 is not in the wheelhouse and its era
# needs numpy 1.x / pandas 1.3.
# scikit-learn is pinned to 1.2.1 on purpose. The TDC property oracles ship as
# pickled RandomForests; the decision-tree node dtype changed in sklearn 1.3, so
# anything newer fails to unpickle JNK3 with
#   "node array from the pickle has an incompatible dtype".
# 1.2.1 is the closest the wheelhouse has to upstream's 1.2.2.
# botorch, tensorboard: both are reached by import chains even for the
# single-objective sEH task. gflownet/utils/metrics.py imports botorch for
# multi-objective hypervolume and gflownet/trainer.py imports
# torch.utils.tensorboard, and scoring_function.py pulls in both transitively.
pip install --no-index \
    numpy "pandas<3" scipy "scikit-learn==1.2.1" networkx \
    matplotlib seaborn tqdm pyyaml requests joblib \
    wandb gitpython omegaconf \
    botorch tensorboard tensorboardX \
    "transformers==4.44.2"

# ---------------------------------------------------------------------------
# PyPI only. Needs the login node's internet.
# ---------------------------------------------------------------------------
echo "== PyPI: PyTDC (without its rdkit-pypi dependency)"
# PyTDC depends on rdkit-pypi, which DRAC blocks in favour of the module, so
# install it with --no-deps and add what it really needs. Stay on 0.4.0:
# 0.4.17+ additionally require biopython.
pip install --no-deps "PyTDC==0.4.0"
pip install fuzzywuzzy

# PyTDC imports rdkit.six, which modern RDKit does not ship, and hides the
# failure behind a bogus "please install rdkit" error. Install the shim plus a
# .pth that loads it, so it applies to every interpreter in this venv and
# survives a later `pip install PyTDC`. See setup/rdkit_six_shim.py.
echo "== installing the rdkit.six shim PyTDC needs"
SITE_PACKAGES="$(python -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
cp setup/rdkit_six_shim.py "$SITE_PACKAGES/rdkit_six_shim.py"
echo "import rdkit_six_shim" > "$SITE_PACKAGES/zzz_rdkit_six_shim.pth"

echo "== PyPI: chemistry helpers"
pip install "rdchiral==1.1.0" "polyleven==0.9.0" "selfies==2.2.0" "gdown==5.2.0"

echo "== installing s3gfn itself (deps already resolved above)"
pip install -e . --no-deps --no-build-isolation

echo
echo "== environment summary"
python - <<'PY'
import sys
print(f"  python           {sys.version.split()[0]}")
for name in ("numpy", "pandas", "torch", "transformers", "tokenizers",
             "rdkit", "torch_geometric"):
    try:
        import importlib
        m = importlib.import_module(name)
        print(f"  {name:16s} {getattr(m, '__version__', '?')}")
    except Exception as exc:
        print(f"  {name:16s} FAILED: {type(exc).__name__}: {exc}")
for name in ("torch_scatter", "torch_sparse", "tdc"):
    try:
        __import__(name)
        print(f"  {name:16s} ok")
    except Exception as exc:
        print(f"  {name:16s} FAILED: {type(exc).__name__}: {exc}")
PY

echo
echo "Next: bash setup/02_download_assets.sh"
echo "Then: source setup/env.sh   (for every session and every job)"
