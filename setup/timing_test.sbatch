#!/bin/bash
# Measure per-step cost so compute for a full reproduction can be budgeted.
# 100 steps, no periodic evaluation, SA-threshold synthesizability.
#
#   sbatch setup/timing_test.sbatch
#
# This measures the cheap path. It does NOT include retrosynthesis, which is
# the paper's default and is CPU-bound -- that has to be measured separately
# once data/envs exists.

#SBATCH --job-name=s3gfn-timing
#SBATCH --account=def-bangliu_gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=0:40:00
#SBATCH --output=logs/timing-%j.out
#SBATCH --error=logs/timing-%j.out

set -euo pipefail

cd "${SLURM_SUBMIT_DIR:-$PWD}"
source setup/env.sh

echo "gpu: $(nvidia-smi --query-gpu=name --format=csv,noheader)"

for MODE in rtb s3gfn; do
    echo
    echo "######## training_mode=$MODE : 100 steps ########"
    START=$(date +%s)
    python -u -m s3gfn.train \
        --task seh \
        --training_mode "$MODE" \
        --num_training_steps 100 \
        --num_warmup_steps 10 \
        --batch_size 64 \
        --replay_batch_size 64 \
        --eval_every 1000000 \
        --eval_samples 64 \
        --buffer_size 6400 \
        --wandb_mode disabled \
        --output_dir outputs/timing \
        --run_name "timing-$MODE" > "logs/timing-inner-$MODE.txt" 2>&1
    END=$(date +%s)
    ELAPSED=$((END - START))
    STEPS=$(grep -cE "^[0-9]+ \{" "logs/timing-inner-$MODE.txt" || echo 0)
    echo "mode=$MODE  wall=${ELAPSED}s  logged_steps=$STEPS"
    if [ "$STEPS" -gt 0 ]; then
        echo "  -> $(python3 -c "print(f'{$ELAPSED/$STEPS:.2f}')") s/step (includes ~25s startup)"
    fi
    tail -3 "logs/timing-inner-$MODE.txt"
done

echo
echo "== timing test finished =="
