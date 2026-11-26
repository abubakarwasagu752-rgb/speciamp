#!/usr/bin/env bash
#SBATCH --job-name=spc-cpu
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=32
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
#
# Step 3a: baselines and the ablation study.
# These are the models that decide whether speciation features earn their
# place, so they run first and on CPU -- gradient boosting on a dataset this
# size does not need a GPU, and pretending otherwise wastes the GPU queue.

source "$(dirname "$0")/_common.sh"

python scripts/train.py \
    --models ridge,rf,gbm,xgboost \
    --ablation \
    --n-jobs "${SLURM_CPUS_PER_TASK:-32}" \
    "${@}"
