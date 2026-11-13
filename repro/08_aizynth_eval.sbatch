#!/bin/bash
# AiZynthFinder success rate on a finished run's molecules. CPU only.
#
#   sbatch repro/08_aizynth_eval.sbatch <final.csv> [label]

# MEMORY: each aizynthcli worker loads its own copy of the ZINC stock (663 MB
# on disk, several GB once in memory) plus the USPTO model. Memory therefore
# scales with --nproc, not just speed. 32 procs on 64G was OOM-killed; budget
# roughly 15 GB per process.
#SBATCH --job-name=aizynth-eval
#SBATCH --account=def-bangliu_cpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=160G
#SBATCH --time=4:00:00
#SBATCH --output=logs/aizynth-%j.out
#SBATCH --error=logs/aizynth-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"

# The aizynth venv, NOT the s3gfn one: it pins rdkit<2024, networkx<3, numpy<2.
module --force purge
module load StdEnv/2023 gcc/12.3 python/3.11.5 rdkit/2023.09.5 arrow/17.0.0
source "$HOME/venvs/aizynth/bin/activate"
export OMP_NUM_THREADS=1

SMILES_FILE="${1:?usage: sbatch repro/08_aizynth_eval.sbatch <final.csv> [label]}"
LABEL="${2:-$(basename "$SMILES_FILE" .csv)}"

python -u repro/08_aizynth_eval.py \
    --smiles-file "$SMILES_FILE" \
    --label "$LABEL" \
    --nproc "${SLURM_CPUS_PER_TASK}" \
    --out "repro/results/08_aizynth_${LABEL}.json"
