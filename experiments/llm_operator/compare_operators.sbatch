#!/bin/bash
# Table 4: ChemDFM-R against the genetic baseline, one job per task.
#
#   mkdir -p logs && sbatch experiments/llm_operator/compare_operators.sbatch

#SBATCH --job-name=cmp-operators
#SBATCH --account=def-bangliu_gpu
#SBATCH --gpus=h100_3g.40gb:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=62G
#SBATCH --time=00:45:00
#SBATCH --array=0-2
#SBATCH --output=logs/cmp-operators-%A_%a.out
#SBATCH --error=logs/cmp-operators-%A_%a.out

set -euo pipefail

cd "${SLURM_SUBMIT_DIR:-$PWD}"
source setup/env.sh
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

TASKS=(repair crossover break)
TASK="${TASKS[$SLURM_ARRAY_TASK_ID]}"

echo "task:   $TASK"
echo "gpu:    $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader)"
echo "commit: $(git rev-parse --short HEAD)"
echo

python -u experiments/llm_operator/compare_operators.py \
    --task "$TASK" \
    --n "${N:-128}" \
    --workers "${SLURM_CPUS_PER_TASK:-8}"

echo
echo "== $TASK done =="
