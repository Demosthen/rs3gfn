#!/bin/bash
# Build the repair pool. Only needed to rebuild the committed one.
#
#   mkdir -p logs && sbatch experiments/llm_operator/build_pool.sbatch

#SBATCH --job-name=build-pool
#SBATCH --account=def-bangliu_gpu
#SBATCH --gpus=h100_3g.40gb:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=62G
#SBATCH --time=2:55:00
#SBATCH --output=logs/build-pool-%j.out
#SBATCH --error=logs/build-pool-%j.out

set -euo pipefail

cd "${SLURM_SUBMIT_DIR:-$PWD}"
source setup/env.sh
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"

echo "gpu:    $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader)"
echo "node:   $(hostname)"
echo "commit: $(git rev-parse --short HEAD)"
echo

python -u experiments/llm_operator/build_pool.py \
    --task "${TASK:-repair}" --force

echo
echo "== done =="
