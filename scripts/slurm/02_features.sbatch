#!/usr/bin/env bash
#SBATCH --job-name=spc-feat
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=16
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
#
# Step 2: build the feature matrix (speciation x peptide descriptors).
# CPU-only and embarrassingly parallel; no GPU needed.

source "$(dirname "$0")/_common.sh"

python scripts/build_features.py \
    --n-jobs "${SLURM_CPUS_PER_TASK:-16}" \
    "${@}"
