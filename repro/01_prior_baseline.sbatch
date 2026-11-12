#!/bin/bash
# Step 1 of the reproduction: the "Prior" row of Table 6.
#
#   sbatch repro/01_prior_baseline.sbatch

#SBATCH --job-name=repro-prior
#SBATCH --account=def-bangliu_gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=3:00:00
#SBATCH --output=logs/repro-prior-%j.out
#SBATCH --error=logs/repro-prior-%j.out

set -euo pipefail

cd "${SLURM_SUBMIT_DIR:-$PWD}"
source setup/env.sh

echo "gpu:    $(nvidia-smi --query-gpu=name --format=csv,noheader)"
echo "commit: $(git rev-parse --short HEAD)"
echo

python -u repro/01_prior_baseline.py --seeds 0 1 2

echo
echo "== done =="
