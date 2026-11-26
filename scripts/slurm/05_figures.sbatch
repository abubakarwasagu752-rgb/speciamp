#!/usr/bin/env bash
#SBATCH --job-name=spc-fig
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=8
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
#
# Step 4: manuscript figures and tables from the trained models.

source "$(dirname "$0")/_common.sh"
python scripts/make_figures.py "${@}"
