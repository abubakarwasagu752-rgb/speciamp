#!/usr/bin/env bash
# Set up the speciamp environment on the KMUTT CPE cluster.
#
# WHY THIS SCRIPT EXISTS
# ----------------------
# /home is at 80% of a 100 GB quota. A conda environment with PyTorch + CUDA is
# 5-10 GB, and pip/conda package caches are several GB more. Installing to the
# default locations would very likely blow the quota mid-install and leave a
# broken environment. Everything here is therefore redirected to a shared or
# scratch filesystem, including the caches that tools silently put in $HOME.
#
# USAGE
#   bash scripts/setup_cluster_env.sh /path/to/shared/folder
#
# Then, in every job script and interactive session:
#   source /path/to/shared/folder/speciamp_env/activate.sh

set -euo pipefail

SHARED_ROOT="${1:-}"
if [[ -z "$SHARED_ROOT" ]]; then
    cat <<'EOF'
ERROR: pass the path to your shared/scratch folder.

    bash scripts/setup_cluster_env.sh /path/to/shared/folder

Find a suitable location with, in rough order of preference:
    echo $SCRATCH
    df -h | grep -vE '^(tmpfs|devtmpfs|overlay)'
    ls -ld /scratch/$USER /shared/$USER /data/$USER /work/$USER 2>/dev/null

Pick one with tens of GB free that is NOT under /home.
EOF
    exit 1
fi

if [[ ! -d "$SHARED_ROOT" ]]; then
    echo "ERROR: $SHARED_ROOT does not exist or is not a directory." >&2
    exit 1
fi
if [[ ! -w "$SHARED_ROOT" ]]; then
    echo "ERROR: $SHARED_ROOT is not writable by $USER." >&2
    exit 1
fi

ENV_ROOT="${SHARED_ROOT%/}/speciamp_env"
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

echo "=============================================================="
echo " speciamp cluster environment setup"
echo "=============================================================="
echo " repo:        $REPO_DIR"
echo " env root:    $ENV_ROOT"
echo

# --- Quota sanity check -------------------------------------------------
echo "--- Filesystem check ---"
echo "Target filesystem:"
df -h "$SHARED_ROOT" | tail -1
AVAIL_GB=$(df -BG --output=avail "$SHARED_ROOT" 2>/dev/null | tail -1 | tr -dc '0-9' || echo "0")
if [[ -n "$AVAIL_GB" && "$AVAIL_GB" -lt 20 ]]; then
    echo
    echo "WARNING: only ${AVAIL_GB}G available. A GPU environment needs ~15-20G."
    read -rp "Continue anyway? [y/N] " ans
    [[ "$ans" =~ ^[Yy]$ ]] || exit 1
fi
echo
echo "Your /home usage (this is what we are avoiding filling):"
df -h "$HOME" 2>/dev/null | tail -1 || true
echo

mkdir -p "$ENV_ROOT"/{cache/pip,cache/conda,cache/hf,cache/torch,cache/mpl,tmp,data,logs}

# --- Redirect every cache that defaults into $HOME ----------------------
export PIP_CACHE_DIR="$ENV_ROOT/cache/pip"
export CONDA_PKGS_DIRS="$ENV_ROOT/cache/conda"
export HF_HOME="$ENV_ROOT/cache/hf"
export TORCH_HOME="$ENV_ROOT/cache/torch"
export MPLCONFIGDIR="$ENV_ROOT/cache/mpl"
export TMPDIR="$ENV_ROOT/tmp"
export XDG_CACHE_HOME="$ENV_ROOT/cache"

# --- Create the environment ---------------------------------------------
VENV="$ENV_ROOT/venv"
if [[ -d "$VENV" ]]; then
    echo "--- Reusing existing virtualenv at $VENV ---"
else
    echo "--- Creating virtualenv ---"
    PYBIN=""
    if command -v module &>/dev/null; then
        # Load a Python module if the site provides one; ignore failures.
        module load Python/3.11 2>/dev/null || module load python/3.11 2>/dev/null \
            || module load Python 2>/dev/null || module load python 2>/dev/null || true
    fi
    for cand in python3.12 python3.11 python3.10 python3; do
        if command -v "$cand" &>/dev/null; then
            VER=$("$cand" -c 'import sys; print(f"{sys.version_info.major}{sys.version_info.minor:02d}")')
            if [[ "$VER" -ge 310 ]]; then PYBIN="$cand"; break; fi
        fi
    done
    if [[ -z "$PYBIN" ]]; then
        echo "ERROR: no Python >= 3.10 found. Try 'module avail python'." >&2
        exit 1
    fi
    echo "Using $PYBIN ($($PYBIN --version))"
    "$PYBIN" -m venv "$VENV"
fi

# shellcheck disable=SC1091
source "$VENV/bin/activate"
python -m pip install --upgrade pip setuptools wheel -q

# --- Detect CUDA and install the matching torch -------------------------
echo
echo "--- GPU / CUDA detection ---"
CUDA_TAG=""
if command -v nvidia-smi &>/dev/null && nvidia-smi &>/dev/null; then
    nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader || true
    DRIVER=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1 | cut -d. -f1)
    echo "Driver major version: $DRIVER"
    # Map driver to a CUDA wheel tag conservatively.
    if   [[ "$DRIVER" -ge 560 ]]; then CUDA_TAG="cu124"
    elif [[ "$DRIVER" -ge 525 ]]; then CUDA_TAG="cu121"
    elif [[ "$DRIVER" -ge 510 ]]; then CUDA_TAG="cu118"
    else CUDA_TAG="cpu"; fi
    echo "Selected PyTorch build: $CUDA_TAG"
else
    echo "No GPU visible here (normal on a login node)."
    echo "Installing the CPU build; re-run this script inside a GPU job to get CUDA,"
    echo "or set CUDA_TAG manually: CUDA_TAG=cu121 bash scripts/setup_cluster_env.sh ..."
    CUDA_TAG="${CUDA_TAG_OVERRIDE:-cpu}"
fi

echo
echo "--- Installing packages ---"
python -m pip install -q -e "$REPO_DIR[ml,dev]"

if [[ "$CUDA_TAG" == "cpu" ]]; then
    python -m pip install -q torch --index-url https://download.pytorch.org/whl/cpu
else
    python -m pip install -q torch --index-url "https://download.pytorch.org/whl/$CUDA_TAG"
fi

# --- Write the activation shim ------------------------------------------
cat > "$ENV_ROOT/activate.sh" <<EOF
# Source this before running anything. It activates the venv AND redirects
# every cache away from the /home quota.
export SPECIAMP_ROOT="$ENV_ROOT"
export SPECIAMP_DATA="$ENV_ROOT/data"
export PIP_CACHE_DIR="$ENV_ROOT/cache/pip"
export CONDA_PKGS_DIRS="$ENV_ROOT/cache/conda"
export HF_HOME="$ENV_ROOT/cache/hf"
export TORCH_HOME="$ENV_ROOT/cache/torch"
export MPLCONFIGDIR="$ENV_ROOT/cache/mpl"
export XDG_CACHE_HOME="$ENV_ROOT/cache"
export TMPDIR="$ENV_ROOT/tmp"
export PYTHONPATH="$REPO_DIR/src:\${PYTHONPATH:-}"
# Keep BLAS from oversubscribing cores; Slurm gives us a fixed allocation.
export OMP_NUM_THREADS="\${SLURM_CPUS_PER_TASK:-4}"
export MKL_NUM_THREADS="\${SLURM_CPUS_PER_TASK:-4}"
source "$VENV/bin/activate"
EOF

echo
echo "--- Verifying ---"
python - <<'PY'
import importlib, sys
print(f"python  {sys.version.split()[0]}")
for mod in ["numpy", "scipy", "pandas", "sklearn", "matplotlib", "xgboost",
            "lightgbm", "shap", "speciamp"]:
    try:
        m = importlib.import_module(mod)
        print(f"  ok  {mod:<12} {getattr(m, '__version__', '')}")
    except Exception as e:
        print(f"  FAIL {mod:<12} {e}")
try:
    import torch
    print(f"  ok  torch        {torch.__version__}  cuda={torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"      device: {torch.cuda.get_device_name(0)}")
except Exception as e:
    print(f"  FAIL torch       {e}")
PY

echo
echo "--- Running the test suite ---"
cd "$REPO_DIR" && python -m pytest tests/ -q 2>&1 | tail -5

cat <<EOF

==============================================================
 Setup complete.

 Activate in every session and job script with:

     source $ENV_ROOT/activate.sh

 Disk used by the environment:
$(du -sh "$ENV_ROOT" 2>/dev/null | sed 's/^/     /')

 Next steps (both need outbound network):
     python scripts/verify_sequences.py --write-status
     python scripts/audit_data.py --limit 2000
==============================================================
EOF
