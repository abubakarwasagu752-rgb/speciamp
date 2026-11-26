#!/usr/bin/env bash
#SBATCH --job-name=spc-smoke
#SBATCH --partition=poc
#SBATCH --cpus-per-task=4
#SBATCH --time=00:10:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
#
# Step 0: 10-minute smoke test on the poc partition.
# Confirms the environment, imports and test suite work on a compute node
# before you queue anything that matters.

source "$(dirname "$0")/_common.sh"

echo "### Test suite"
python -m pytest tests/ -q

echo
echo "### End-to-end sanity check of the solver"
python - <<'PY'
from speciamp.speciation import Solution, speciate_at_pH
from speciamp.peptide.ionization import net_charge
from speciamp.peptide.library import get_peptide

sol = Solution.simple("lactic", 0.05, fraction_as_salt=0.5, nacl_M=0.1)
res = speciate_at_pH(sol, 5.0)
print(f"lactic 50 mM, half as salt, 0.1 M NaCl, pH 5.0")
print(f"  undissociated : {res.undissociated('lactic')*1000:.3f} mM")
print(f"  ionic strength: {res.ionic_strength:.4f} M")
print(f"  conditional pKa: {res.conditional_pka['lactic'][0]:.3f}")
print(f"  nisin A charge : {net_charge(get_peptide('nisin_A'), 5.0):+.2f}")
PY
