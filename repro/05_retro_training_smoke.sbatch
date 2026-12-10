#!/bin/bash
# Plumbing test: does the training loop work with retrosynthesis switched ON?
#
# We have verified the retro evaluator in isolation (16.9 ms/molecule) and the
# training loop with SA-threshold synthesizability. Not yet verified: the two
# together, where the evaluator's multiprocessing workers run inside a GPU job.
#
# Uses ZINCFrag, so the numbers are not meaningful -- only "does it run".
# Also exercises the corrected paper hyperparameters (beta 25, alpha 1e-3).

#SBATCH --job-name=retro-train-smoke
#SBATCH --account=def-bangliu_gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=1:00:00
#SBATCH --output=logs/retro-train-smoke-%j.out
#SBATCH --error=logs/retro-train-smoke-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
source setup/env.sh

echo "cpus: ${SLURM_CPUS_PER_TASK}"
echo

python -u -m s3gfn.train \
    --task seh \
    --training_mode s3gfn \
    --use_retrosynthesis \
    --retro_env zincfrag_hb \
    --retro_steps 3 \
    --beta 25 \
    --aux_coefficient 1e-3 \
    --num_training_steps 100 \
    --num_warmup_steps 10 \
    --batch_size 64 \
    --replay_batch_size 64 \
    --buffer_size 6400 \
    --eval_every 50 \
    --eval_samples 256 \
    --wandb_mode disabled \
    --output_dir outputs/retro-smoke \
    --run_name retro-smoke

echo
echo "== finished =="
