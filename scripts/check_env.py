#!/usr/bin/env python3
"""Can this interpreter run the pipeline? Checks imports, nothing else.

Exists because the full environment build pulls xgboost, lightgbm, shap and
torch over the network onto a shared filesystem, which is slow and entirely
unnecessary for the core results. Stages 0-4 of run_pipeline.sh -- the test
suite, the bias map, both controlled experiments and the predictive CLI --
need only the standard scientific stack, which most conda bases already have.

    python scripts/check_env.py

Exit 0 means: run the pipeline now, skip the install.
"""
from __future__ import annotations

import importlib.util
import sys

REQUIRED = {
    "numpy": "arrays", "scipy": "optimisation and statistics",
    "pandas": "tables", "sklearn": "baseline regressors",
    "matplotlib": "figures",
}
OPTIONAL = {
    "pytest": "stage 0, the test suite",
    "joblib": "parallel featurisation (falls back to serial)",
    "requests": "network gates only (verify_sequences, audit_data)",
    "pyarrow": "parquet output (falls back to CSV)",
    "xgboost": "an extra ablation model (ridge/rf/gbm cover it)",
    "lightgbm": "an extra ablation model",
    "shap": "not used by any pipeline stage",
    "torch": "only if Gate 2 returns USABLE and we train neural models",
}


def have(mod: str) -> bool:
    try:
        return importlib.util.find_spec(mod) is not None
    except (ImportError, ValueError):
        return False


def main() -> int:
    print(f"python {sys.version.split()[0]}\n{sys.executable}\n")

    missing = []
    print("required:")
    for mod, why in REQUIRED.items():
        ok = have(mod)
        version = ""
        if ok:
            try:
                version = getattr(__import__(mod), "__version__", "")
            except Exception:  # noqa: BLE001
                version = ""
        print(f"  {'ok ' if ok else 'MISSING'} {mod:<12} {version:<10} {why}")
        if not ok:
            missing.append(mod)

    print("\noptional:")
    for mod, why in OPTIONAL.items():
        print(f"  {'ok ' if have(mod) else '-  '} {mod:<12} {'':<10} {why}")

    print()
    if missing:
        print("VERDICT: cannot run yet. Install just these:")
        print(f"  conda install -y {' '.join('scikit-learn' if m == 'sklearn' else m for m in missing)}")
        print("Do NOT install xgboost/lightgbm/shap/torch to get started.")
        return 1

    print("VERDICT: ready. Skip the environment build entirely and run:")
    print("  export PYTHONPATH=$PWD/src")
    print("  bash run_pipeline.sh")
    if not have("pytest"):
        print("\n(pytest is absent, so stage 0 will fail and the other stages")
        print(" will still run. 'conda install -y pytest' if you want it.)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
