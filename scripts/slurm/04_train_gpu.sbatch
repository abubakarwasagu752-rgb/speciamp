#!/usr/bin/env bash
#SBATCH --job-name=spc-gpu
#SBATCH --partition=gpul40
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
#SBATCH --signal=B:USR1@300
#
# Step 3b: GPU training with checkpoint/resume.
#
# The 12 h partition limit means long runs MUST be restartable. We trap
# SIGUSR1 (sent 300 s before the limit by --signal above), checkpoint, and
# resubmit automatically. Without this a 14 h run silently loses everything.
#
#   sbatch scripts/slurm/04_train_gpu.sbatch
# Other partitions: --partition=gpu4090 / gpu3080 / gpua4000 (see sinfo)

source "$(dirname "$0")/_common.sh"

CKPT_DIR="${SPECIAMP_DATA:-.}/checkpoints/${SLURM_JOB_NAME}"
mkdir -p "$CKPT_DIR"

# Resubmit ourselves when the time limit approaches.
_requeue() {
    echo "[$(date -Is)] SIGUSR1 received: checkpointing and resubmitting."
    touch "$CKPT_DIR/.please_checkpoint"
    sleep 240   # give the trainer time to flush a checkpoint
    if [[ "${SPECIAMP_AUTO_REQUEUE:-1}" == "1" ]]; then
        sbatch "$0" "${@}"
        echo "Resubmitted."
    fi
    exit 0
}
trap _requeue USR1

python scripts/train.py \
    --models mlp \
    --device cuda \
    --checkpoint-dir "$CKPT_DIR" \
    --resume \
    "${@}" &

wait $!
