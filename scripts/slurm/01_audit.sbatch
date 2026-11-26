#!/usr/bin/env bash
#SBATCH --job-name=spc-audit
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=4
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
#
# Step 1: verify peptide sequences and audit pH coverage.
# Needs outbound HTTPS (UniProt + DBAASP). Run this BEFORE any modelling --
# its verdict decides the modelling strategy.
#
#   mkdir -p logs && sbatch scripts/slurm/01_audit.sbatch

source "$(dirname "$0")/_common.sh"

echo "### Verifying peptide sequences against UniProt"
python scripts/verify_sequences.py --write-status || {
    echo "Sequence verification could not complete (network?). Continuing to the audit."
}

echo
echo "### Auditing pH coverage in DBAASP"
python scripts/audit_data.py "${@}"

echo
echo "### Read this before proceeding:"
cat "${SPECIAMP_DATA:-.}/reports/coverage_audit.txt" 2>/dev/null \
    || cat reports/coverage_audit.txt 2>/dev/null \
    || echo "(no coverage report produced)"
