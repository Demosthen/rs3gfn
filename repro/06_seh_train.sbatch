#!/bin/bash
# Step 2: sEH training, the paper's Table 1.
#
# 3 training modes x 3 seeds = 9 runs, as a SLURM array so they queue
# independently.
#
#   sbatch repro/06_seh_train.sbatch                      # Enamine (stock_hb)
#   RETRO_ENV=zincfrag_hb sbatch repro/06_seh_train.sbatch  # ZINCFrag
#
# Hyperparameters follow the PAPER, not the code defaults:
#   beta 25           (code default 50 is the PMO value)
#   aux_coefficient   1e-3 (code default 1e-4)
#   retro_steps 3     (code default 2)
#   buffer 6400, batch 64, 5000 steps
#
# Modes:
#   s3gfn          the method: positive-only RTB + contrastive auxiliary loss
#   reward_shaping RTB+RS baseline, reward zeroed for unsynthesizable
#   rtb            unconstrained baseline
#
# The in-run final evaluation does NOT follow the paper's protocol (it scores
# all 6,400 generated instead of a random 1,000 subsample). Use
# repro/07_seh_eval.py on the saved checkpoint for the comparable numbers.

#SBATCH --job-name=seh-train
#SBATCH --account=def-bangliu_gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=16:00:00
#SBATCH --array=0-8
#SBATCH --output=logs/seh-train-%A_%a.out
#SBATCH --error=logs/seh-train-%A_%a.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
source setup/env.sh

RETRO_ENV="${RETRO_ENV:-stock_hb}"

if [ ! -d "data/envs/${RETRO_ENV}" ]; then
    echo "!! data/envs/${RETRO_ENV} does not exist." >&2
    echo "   Build it first, or set RETRO_ENV to one that does." >&2
    ls data/envs 2>/dev/null >&2 || echo "   (data/envs is empty)" >&2
    exit 1
fi

MODES=(s3gfn s3gfn s3gfn reward_shaping reward_shaping reward_shaping rtb rtb rtb)
SEEDS=(0 1 2 0 1 2 0 1 2)
MODE="${MODES[$SLURM_ARRAY_TASK_ID]}"
SEED="${SEEDS[$SLURM_ARRAY_TASK_ID]}"
RUN="seh-${MODE}-s${SEED}-${RETRO_ENV}"

echo "run:       $RUN"
echo "mode:      $MODE"
echo "seed:      $SEED"
echo "retro_env: $RETRO_ENV"
echo "gpu:       $(nvidia-smi --query-gpu=name --format=csv,noheader)"
echo "commit:    $(git rev-parse --short HEAD)"
echo

python -u -m s3gfn.train \
    --task seh \
    --training_mode "$MODE" \
    --seed "$SEED" \
    --use_retrosynthesis \
    --retro_env "$RETRO_ENV" \
    --retro_steps 3 \
    --beta 25 \
    --aux_coefficient 1e-3 \
    --num_training_steps 5000 \
    --num_warmup_steps 100 \
    --batch_size 64 \
    --replay_batch_size 64 \
    --buffer_size 6400 \
    --eval_every 500 \
    --eval_samples 1000 \
    --wandb_mode offline \
    --output_dir "outputs/${RUN}" \
    --run_name "$RUN"

echo
echo "== $RUN finished =="
echo "Now run the paper-protocol evaluation:"
echo "  python repro/07_seh_eval.py --checkpoint outputs/${RUN}/..."
