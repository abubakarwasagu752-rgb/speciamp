#!/usr/bin/env bash
# speciamp: run the whole pipeline in order.
#
#   bash run_pipeline.sh            # everything that needs no network
#   bash run_pipeline.sh --all      # including the two network gates
#   bash run_pipeline.sh --gates    # only the network gates
#
# Stages 1-4 need no network, no database and no cluster scheduler, so they
# always run and always produce the manuscript's core results. Stages 5-7
# depend on DBAASP and UniProt and are skipped unless --all or --gates.

set -uo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")"
export PYTHONPATH="${PWD}/src:${PYTHONPATH:-}"
PY="${PYTHON:-python}"
REPORTS="${SPECIAMP_DATA:-$PWD}/reports"
mkdir -p "$REPORTS" logs

RUN_GATES=0
RUN_LOCAL=1
case "${1:-}" in
    --all)   RUN_GATES=1 ;;
    --gates) RUN_GATES=1; RUN_LOCAL=0 ;;
    --help|-h) sed -n '2,12p' "$0"; exit 0 ;;
esac

FAILED=()
step() {
    local name="$1"; shift
    echo
    echo "=============================================================="
    echo "  $name"
    echo "=============================================================="
    if "$@"; then
        echo "[ok] $name"
    else
        echo "[FAILED] $name"
        FAILED+=("$name")
    fi
}

if [[ $RUN_LOCAL -eq 1 ]]; then
    step "0/ test suite" \
        "$PY" -m pytest tests/ -q

    step "1/ bias map  (Figure 1: how wrong is the literature calculation?)" \
        "$PY" scripts/bias_map.py

    step "2/ activity-correction experiment  (null + positive controls)" \
        "$PY" scripts/experiment_activity_correction.py

    step "3/ pH-extrapolation experiment  (justifies 'Prediction' in the title)" \
        "$PY" scripts/experiment_ph_extrapolation.py

    step "4/ predictive demo  (nisin A x lactic across pH)" \
        "$PY" scripts/predict.py --peptide nisin_A --acid lactic \
            --acid-mM 50 --nacl-mM 150 --out "$REPORTS/predict_nisin_lactic.csv"

    step "4b/ screen  (all peptides x all acids, ranked)" \
        "$PY" scripts/predict.py --screen --out "$REPORTS/screen.csv"
fi

if [[ $RUN_GATES -eq 1 ]]; then
    step "5/ GATE 1: verify peptide sequences against UniProt" \
        "$PY" scripts/verify_sequences.py --write-status

    step "6/ GATE 2: audit pH coverage in DBAASP" \
        "$PY" scripts/audit_data.py --limit 2000

    # Only meaningful once Gate 2 has produced records.
    if [[ -f "${SPECIAMP_DATA:-$PWD}/data/interim/dbaasp_records.parquet" \
       || -f "${SPECIAMP_DATA:-$PWD}/data/interim/dbaasp_records.csv" ]]; then
        step "7/ build features from the audited records" \
            "$PY" scripts/build_features.py --n-jobs "${SLURM_CPUS_PER_TASK:-4}"
        step "8/ ablation on real data" \
            "$PY" scripts/train.py --models ridge,xgboost --ablation \
                --n-jobs "${SLURM_CPUS_PER_TASK:-4}"
    else
        echo
        echo "[skip] stages 7-8: no DBAASP records were retrieved."
    fi
fi

echo
echo "=============================================================="
echo "  SUMMARY"
echo "=============================================================="
if [[ ${#FAILED[@]} -eq 0 ]]; then
    echo "  all stages completed"
else
    echo "  ${#FAILED[@]} stage(s) failed:"
    printf '    - %s\n' "${FAILED[@]}"
fi
echo
echo "  Reports in: $REPORTS"
ls -1 "$REPORTS" 2>/dev/null | sed 's/^/    /'
echo
echo "  Read first:"
echo "    $REPORTS/bias_summary.txt"
echo "    $REPORTS/ph_extrapolation_verdict.txt"
echo "    $REPORTS/activity_correction_verdict.txt"
[[ ${#FAILED[@]} -eq 0 ]] || exit 1
