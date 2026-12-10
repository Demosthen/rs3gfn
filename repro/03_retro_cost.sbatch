#!/bin/bash
# Measure retrosynthesis cost and the prior's positive ratio on ZINCFrag.
#   sbatch repro/03_retro_cost.sbatch
#SBATCH --job-name=retro-cost
#SBATCH --account=def-bangliu_gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=2:00:00
#SBATCH --output=logs/retro-cost-%j.out
#SBATCH --error=logs/retro-cost-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
source setup/env.sh
echo "cpus: ${SLURM_CPUS_PER_TASK}"
python -u repro/03_retro_cost.py --num_samples 2000 --num_workers "${SLURM_CPUS_PER_TASK}"
