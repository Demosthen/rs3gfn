# Activate the s3gfn environment. Source this, do not execute it:
#
#   source setup/env.sh
#
# Also safe to source from an sbatch script.

# RDKit must be loaded as a module BEFORE the venv is activated: on DRAC the
# pip wheel is a dummy that refuses to install.
module --force purge >/dev/null 2>&1
module load StdEnv/2023 gcc/12.3 python/3.11.5 rdkit/2024.09.6

source "$HOME/venvs/s3gfn/bin/activate"

# Model weights live in /project, not /home: /home has a 500k file quota and
# /scratch is purged on an access-time policy.
export HF_HOME="/project/def-bangliu/$USER/hf_cache"
export TDC_CACHE="/project/def-bangliu/$USER/tdc_data"
mkdir -p "$HF_HOME" "$TDC_CACHE"

# Compute nodes have no internet. Jobs must run fully from cache.
# The download script unsets these; everything else should leave them on.
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"

export TOKENIZERS_PARALLELISM=false

# src/ layout: the package is installed with -e but PYTHONPATH keeps the
# `python -m s3gfn.train` entry point working from any directory.
S3GFN_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export S3GFN_ROOT
export PYTHONPATH="$S3GFN_ROOT/src:${PYTHONPATH:-}"
