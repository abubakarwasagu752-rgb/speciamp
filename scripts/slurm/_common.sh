#!/usr/bin/env bash
# Shared preamble for every speciamp Slurm job. Sourced, never run directly.
#
# Responsibilities:
#   - activate the environment on shared storage (never /home)
#   - fail loudly and early if the environment is missing
#   - record provenance (git commit, node, GPU) into the log
#   - make the job restart-safe, since GPU partitions cap at 12 hours

set -euo pipefail

# SPECIAMP_ENV must point at the directory created by setup_cluster_env.sh.
# Set it once in ~/.bashrc:  export SPECIAMP_ENV=/path/to/shared/speciamp_env
if [[ -z "${SPECIAMP_ENV:-}" ]]; then
    echo "ERROR: SPECIAMP_ENV is not set." >&2
    echo "  export SPECIAMP_ENV=/path/to/shared/folder/speciamp_env" >&2
    echo "  (create it first with scripts/setup_cluster_env.sh)" >&2
    exit 1
fi
if [[ ! -f "$SPECIAMP_ENV/activate.sh" ]]; then
    echo "ERROR: $SPECIAMP_ENV/activate.sh not found." >&2
    echo "Run: bash scripts/setup_cluster_env.sh <shared-folder>" >&2
    exit 1
fi

# shellcheck disable=SC1091
source "$SPECIAMP_ENV/activate.sh"

REPO_DIR="${SPECIAMP_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
cd "$REPO_DIR"

echo "=============================================================="
echo " job          ${SLURM_JOB_NAME:-interactive} (${SLURM_JOB_ID:-none})"
echo " partition    ${SLURM_JOB_PARTITION:-n/a}"
echo " node         $(hostname)"
echo " cpus         ${SLURM_CPUS_PER_TASK:-?}"
echo " started      $(date -Is)"
echo " repo         $REPO_DIR"
echo " commit       $(git -C "$REPO_DIR" rev-parse --short HEAD 2>/dev/null || echo 'not a git repo')"
echo " dirty        $(git -C "$REPO_DIR" status --porcelain 2>/dev/null | wc -l) uncommitted files"
echo " python       $(python --version 2>&1)"
echo " data root    ${SPECIAMP_DATA:-unset}"
if command -v nvidia-smi &>/dev/null && nvidia-smi &>/dev/null; then
    echo " gpu          $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | paste -sd'; ')"
fi
echo "=============================================================="
echo

# Report wall-clock on exit so time limits can be tuned from real data.
_speciamp_start=$SECONDS
_speciamp_on_exit() {
    local code=$?
    local elapsed=$((SECONDS - _speciamp_start))
    echo
    echo "--------------------------------------------------------------"
    printf " finished %s  exit=%d  elapsed=%02d:%02d:%02d\n" \
        "$(date -Is)" "$code" $((elapsed/3600)) $((elapsed%3600/60)) $((elapsed%60))
    if [[ $code -ne 0 ]]; then
        echo " FAILED. Check the log above."
    fi
    echo "--------------------------------------------------------------"
}
trap _speciamp_on_exit EXIT
