#!/bin/bash
# Truncation test for ChemDFM-R's reasoning trace (table 3).
#
#   mkdir -p logs && sbatch experiments/llm_generator/trace_test.sbatch

#SBATCH --job-name=trace-test
#SBATCH --account=def-bangliu_gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --time=2:00:00
#SBATCH --output=logs/trace-test-%j.out
#SBATCH --error=logs/trace-test-%j.out

set -euo pipefail

cd "${SLURM_SUBMIT_DIR:-$PWD}"
source setup/env.sh
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"

echo "gpu:    $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader)"
echo "node:   $(hostname)"
echo "commit: $(git rev-parse --short HEAD)"
echo

python -u experiments/llm_generator/trace_test.py \
    --n "${N:-512}" --batch_size "${BS:-16}" \
    --out experiments/llm_generator/results/trace_test.json

echo
echo "== done =="
