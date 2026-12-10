CONDA_ENV="${CONDA_ENV:-$HOME/miniconda3/envs/rs3gfn}"
export PATH="$CONDA_ENV/bin:$PATH"

SCRATCH_ROOT="/network/scratch/${USER:0:1}/${USER}"
export HF_HOME="${HF_HOME:-$SCRATCH_ROOT/hf_cache}"
export TDC_CACHE="${TDC_CACHE:-$SCRATCH_ROOT/tdc_data}"
mkdir -p "$HF_HOME" "$TDC_CACHE"

export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"

S3GFN_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export S3GFN_ROOT
export PYTHONPATH="$S3GFN_ROOT/src:${PYTHONPATH:-}"
export S3GFN_SCRATCH="$SCRATCH_ROOT"
