#!/bin/bash
# Build the retrosynthesis action space from ZINCFrag + the paper's 105
# reaction templates. CPU only, so it uses the CPU allocation.
#
#   sbatch repro/02_build_zincfrag_env.sbatch
#
# ZINCFrag (200k blocks) is the public substitute for Enamine Stock, which is
# what the paper used but which needs a registered account to download. Both
# methods get judged against whichever library this builds, so the S3-GFN vs
# RTB+RS comparison still holds; only the absolute positive ratio shifts.
#
# Templates: hb.txt = 105 (13 unimolecular + 92 bimolecular), which is what the
# paper states. NOT hb_edited.txt, despite what data/README.md says.

#SBATCH --job-name=zincfrag-env
#SBATCH --account=def-bangliu_cpu
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --time=8:00:00
#SBATCH --output=logs/zincfrag-env-%j.out
#SBATCH --error=logs/zincfrag-env-%j.out

set -euo pipefail

cd "${SLURM_SUBMIT_DIR:-$PWD}"
source setup/env.sh

echo "host:    $(hostname)"
echo "cpus:    ${SLURM_CPUS_PER_TASK}"
echo "blocks:  $(zcat data/building_blocks/zincfrag.smi.gz | wc -l)"
echo "templates: $(grep -cve '^\s*$' data/templates/hb.txt)"
echo

cd data
time python -u scripts/b_create_env.py \
    -b ./building_blocks/zincfrag.smi.gz \
    -t ./templates/hb.txt \
    -o ./envs/zincfrag_hb \
    --cpu "${SLURM_CPUS_PER_TASK}"

echo
echo "== built =="
du -sh envs/zincfrag_hb
ls -la envs/zincfrag_hb | head -20
