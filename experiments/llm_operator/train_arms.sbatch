#!/bin/bash
# Table 5: six baseline seeds against six repair seeds, 500 steps each.
#
#   mkdir -p logs && sbatch experiments/llm_operator/train_arms.sbatch

#SBATCH --job-name=train-arms
#SBATCH --account=def-bangliu_gpu
#SBATCH --gpus=h100_3g.40gb:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=01:45:00
#SBATCH --array=0-11
#SBATCH --output=logs/train-arms-%A_%a.out
#SBATCH --error=logs/train-arms-%A_%a.out

set -euo pipefail

cd "${SLURM_SUBMIT_DIR:-$PWD}"
source setup/env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

POOL=experiments/llm_operator/pools/repair_pool.smi
RETRO_ENV="${RETRO_ENV:-zincfrag_hb}"
STEPS="${STEPS:-500}"

# Tasks 0-5 are the baseline seeds, 6-11 the repair seeds.
SEED=$(( SLURM_ARRAY_TASK_ID % 6 ))
if [ "$SLURM_ARRAY_TASK_ID" -lt 6 ]; then
    ARM=baseline
    OPFLAGS=()
else
    ARM=repair
    if [ ! -f "$POOL" ]; then
        echo "!! $POOL missing; run experiments/llm_operator/build_pool.sbatch" >&2
        exit 1
    fi
    OPFLAGS=(--repair_pool_file "$POOL")
fi

RUN="seh-s3gfn-s${SEED}-${RETRO_ENV}-strict-${STEPS}-${ARM}"

echo "run:    $RUN"
echo "gpu:    $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader)"
echo "commit: $(git rev-parse --short HEAD)"
echo

python -u -m s3gfn.train \
    --task seh \
    --training_mode s3gfn \
    --seed "$SEED" \
    --use_retrosynthesis \
    --retro_env "$RETRO_ENV" \
    --retro_steps 3 \
    --retro_strict_cache \
    --beta 25 \
    --aux_coefficient 1e-3 \
    --num_training_steps "$STEPS" \
    --num_warmup_steps 100 \
    --batch_size 64 \
    --replay_batch_size 64 \
    --buffer_size 6400 \
    --operator_every 50 \
    --operator_warmup 100 \
    --operator_pairs 32 \
    "${OPFLAGS[@]}" \
    --eval_every 250 \
    --eval_samples 1000 \
    --save_periodic_every 250 \
    --wandb_mode offline \
    --output_dir "outputs/${RUN}" \
    --run_name "$RUN"

echo
echo "== $RUN done =="
