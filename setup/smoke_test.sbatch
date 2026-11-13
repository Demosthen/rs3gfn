#!/bin/bash
# Shortest run that exercises the whole S3-GFN loop: sample -> score -> TB loss.
# No retrosynthesis, so no building-block data is needed.
#
#   sbatch setup/smoke_test.sbatch
#
# Expect a few minutes. If this passes, the environment is good and the only
# thing still missing for a real run is the retrosynthesis action space.

#SBATCH --job-name=s3gfn-smoke
#SBATCH --account=def-bangliu_gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=0:30:00
#SBATCH --output=logs/smoke-%j.out
#SBATCH --error=logs/smoke-%j.out

set -euo pipefail

cd "${SLURM_SUBMIT_DIR:-$PWD}"
source setup/env.sh

echo "host:   $(hostname)"
echo "gpu:    $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader)"
echo "commit: $(git rev-parse --short HEAD 2>/dev/null || echo 'not committed yet')"
echo

echo "############ 1/2  model check ############"
python -u setup/verify_model.py
echo

echo "############ 2/2  training loop ############"

# --task seh            cheapest reward: the pretrained proxy, no docking
# --training_mode rtb   no synthesizability gating, so the fewest moving parts
# synthesizability falls back to an SA-score threshold without
#   --use_retrosynthesis, which is what lets this run with no data downloads
python -u -m s3gfn.train \
    --task seh \
    --training_mode rtb \
    --num_training_steps 20 \
    --num_warmup_steps 2 \
    --batch_size 32 \
    --replay_batch_size 32 \
    --eval_every 10 \
    --eval_samples 64 \
    --buffer_size 256 \
    --wandb_mode disabled \
    --output_dir outputs/smoke \
    --run_name smoke

echo
echo "== smoke test finished =="
