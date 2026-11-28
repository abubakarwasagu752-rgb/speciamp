#!/usr/bin/env python3
"""Train models and run the speciation ablation.

The ablation is the experiment, not a diagnostic. Its central row compares
literature-style Henderson-Hasselbalch acid features against activity-corrected
speciation features, holding model, splits and target fixed. That difference is
the paper's methodological claim, and this script is what measures it.

Usage
-----
    python scripts/train.py --models ridge,xgboost --ablation
    python scripts/train.py --models mlp --device cuda --resume
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from speciamp.features import ABLATION_SETS, ALL_FEATURES  # noqa: E402
from speciamp.models.ml import (  # noqa: E402
    DILUTION_FLOOR,
    cross_validate,
    feature_importance,
    interpret_ablation,
    run_ablation,
)
from speciamp.models.splits import (  # noqa: E402
    combined_groups,
    organism_groups,
    peptide_cluster_groups,
)

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s %(levelname)-7s %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger("train")


def _load(processed: Path) -> pd.DataFrame:
    for name in ["features.parquet", "features.csv"]:
        p = processed / name
        if p.exists():
            return pd.read_parquet(p) if p.suffix == ".parquet" else pd.read_csv(p)
    raise FileNotFoundError(
        f"No feature table in {processed}. Run scripts/build_features.py first."
    )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", default="ridge,xgboost")
    ap.add_argument("--ablation", action="store_true",
                    help="run the full nested feature-set ablation")
    ap.add_argument("--grouping", default="peptide",
                    choices=["peptide", "organism", "both"],
                    help="what must not leak between train and test")
    ap.add_argument("--identity-threshold", type=float, default=0.8)
    ap.add_argument("--n-splits", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-jobs", type=int, default=1)
    ap.add_argument("--target", default="log10_mic_mg_L")
    ap.add_argument("--importance", action="store_true",
                    help="also compute out-of-fold permutation importance")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--checkpoint-dir", default=None)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--keep-inferred-ph-feature", action="store_true",
                    help="keep pH and pH_surface as model features even when "
                         "most rows carry a medium-inferred pH. Not "
                         "recommended: a nominal pH attached to a medium name "
                         "is a relabelling of that medium, so the model can "
                         "learn assay protocol and call it pH dependence")
    args = ap.parse_args()

    root = Path(args.data_root or os.environ.get("SPECIAMP_DATA", REPO_ROOT))
    processed = root / "data" / "processed"
    reports = root / "reports"
    reports.mkdir(parents=True, exist_ok=True)

    df = _load(processed)

    # A pH that was inferred from the medium name is not a measurement; it is
    # one nominal number per medium. Left in the feature matrix it lets the
    # model learn medium identity, which tracks organism, laboratory and
    # protocol, and report the result as pH dependence. That is precisely the
    # failure the coverage audit exists to prevent, arriving by a side door.
    PH_FEATURES = ("pH", "pH_surface")
    dropped_ph: list[str] = []
    if "ph_source" in df.columns and not args.keep_inferred_ph_feature:
        frac = float((df["ph_source"] == "medium_inferred").mean())
        if frac > 0.5:
            dropped_ph = [c for c in PH_FEATURES if c in df.columns]
            if dropped_ph:
                log.warning("")
                log.warning("%.1f%% of rows carry a medium-inferred pH, so "
                            "%s are dropped from", 100 * frac,
                            " and ".join(dropped_ph))
                log.warning("the feature set. Those values are nominal per "
                            "medium, and a model given them can learn the "
                            "medium rather than the chemistry.")
                log.warning("Pass --keep-inferred-ph-feature to override.")
                log.warning("")
                df = df.drop(columns=dropped_ph)
    log.info("loaded %d rows, %d columns", *df.shape)

    if args.target not in df.columns:
        log.error("target %r not in the feature table", args.target)
        return 1
    y = df[args.target].to_numpy(dtype=float)

    sequences = df["sequence"].astype(str).tolist() if "sequence" in df else None
    species = df["target_species"].astype(str).tolist() if "target_species" in df else None

    if args.grouping == "peptide":
        if sequences is None:
            log.error("peptide grouping needs a 'sequence' column")
            return 1
        groups = peptide_cluster_groups(sequences, args.identity_threshold)
    elif args.grouping == "organism":
        if species is None:
            log.error("organism grouping needs a 'target_species' column")
            return 1
        groups = organism_groups(species)
    else:
        groups = combined_groups(sequences or [], species or [],
                                 args.identity_threshold)
        n_comb = len(np.unique(groups))
        n_pep = len(np.unique(peptide_cluster_groups(sequences or [],
                                                     args.identity_threshold)))
        log.info("joint grouping: %d components (peptide-only gives %d)",
                 n_comb, n_pep)
        if n_comb < args.n_splits:
            log.error("")
            log.error("Only %d connected component(s): peptides and organisms "
                      "are too densely crossed to separate both at once.", n_comb)
            log.error("That is the dataset refusing the claim, not a code "
                      "failure. Use --grouping peptide and state in the methods "
                      "that joint generalisation could not be tested.")
            return 1

    n_groups = len(np.unique(groups))
    log.info("grouping=%s -> %d groups", args.grouping, n_groups)
    if n_groups < args.n_splits:
        log.error("only %d groups for %d folds; reduce --n-splits",
                  n_groups, args.n_splits)
        return 1

    models = [m.strip() for m in args.models.split(",") if m.strip()]
    results: dict[str, object] = {}

    if args.ablation:
        log.info("running ablation: %d models x %d feature sets",
                 len(models), len(ABLATION_SETS))
        table = run_ablation(
            df, y, groups, ABLATION_SETS, models=models,
            n_splits=args.n_splits, seed=args.seed, n_jobs=args.n_jobs,
            sequences=sequences,
        )
        if table.empty:
            log.error("ablation produced no results")
            return 1
        table.to_csv(reports / "ablation.csv", index=False)
        text = interpret_ablation(table)
        (reports / "ablation_interpretation.txt").write_text(text + "\n")

        print("\n" + table.to_string(index=False))
        print("\n" + text)
        print(f"\nTwo-fold dilution resolution = {DILUTION_FLOOR:.3f} log10 units; "
              "differences below this are at the measurement floor.")
        results["ablation"] = table.to_dict(orient="records")
    else:
        feats = [f for f in ALL_FEATURES if f in df.columns]
        rows = []
        for m in models:
            res = cross_validate(
                df, y, groups, model=m, feature_set="all", features=feats,
                n_splits=args.n_splits, seed=args.seed, n_jobs=args.n_jobs,
                sequences=sequences,
            )
            rows.append(res.as_row())
            log.info("%-10s RMSE=%.4f R2=%.4f", m, res.rmse, res.r2)
        table = pd.DataFrame(rows)
        table.to_csv(reports / "cv_results.csv", index=False)
        print("\n" + table.to_string(index=False))
        results["cv"] = rows

    # --- how much variance could ANY model reach? -------------------------
    # An R2 reported without a reproducibility ceiling beside it is
    # uninterpretable. The same peptide against the same organism, measured in
    # different studies, disagrees; that disagreement is irreducible and caps
    # what any model can explain.
    if {"sequence", "target_species"} <= set(df.columns):
        rep = df.groupby(["sequence", "target_species"])["log10_mic_mg_L"].agg(
            ["count", "std", "min", "max"])
        rep = rep[rep["count"] >= 2]
        if len(rep) >= 30:
            total_var = float(df["log10_mic_mg_L"].var())
            noise_var = float((rep["std"] ** 2).mean())
            ceiling = 1.0 - noise_var / total_var if total_var > 0 else float("nan")
            spread = (rep["max"] - rep["min"])
            over = float((spread > DILUTION_FLOOR).mean())
            log.info("")
            log.info("MEASUREMENT CEILING")
            log.info("  %d peptide x organism pairs measured more than once "
                     "(%d rows)", len(rep), int(rep["count"].sum()))
            log.info("  median replicate SD    %.3f log10 units",
                     float(rep["std"].median()))
            log.info("  median replicate range %.3f  (one dilution step "
                     "= %.3f)", float(spread.median()), DILUTION_FLOOR)
            log.info("  pairs disagreeing by more than one step: %.0f%%",
                     100 * over)
            log.info("  irreducible variance   %.0f%% of total",
                     100 * noise_var / total_var)
            log.info("  CEILING ON R2          %.3f", ceiling)
            cv_rows = results.get("cv") or []
            best = max((float(r.get("R2", float("nan"))) for r in cv_rows),
                       default=float("nan")) if cv_rows else float("nan")
            if np.isfinite(best) and ceiling > 0:
                log.info("  best model reached     %.3f  (%.0f%% of the "
                         "ceiling)", best, 100 * best / ceiling)
            log.info("")
            results["measurement_ceiling"] = {
                "n_repeated_pairs": int(len(rep)),
                "n_rows": int(rep["count"].sum()),
                "median_replicate_sd": float(rep["std"].median()),
                "median_replicate_range": float(spread.median()),
                "frac_above_one_dilution": over,
                "irreducible_variance_frac": float(noise_var / total_var),
                "r2_ceiling": float(ceiling),
            }

    if args.importance:
        feats = [f for f in ALL_FEATURES if f in df.columns]
        imp = feature_importance(df, y, groups, feats, model=models[-1],
                                 seed=args.seed, n_jobs=args.n_jobs)
        imp.to_csv(reports / "feature_importance.csv", index=False)
        print("\nTop 15 features by out-of-fold permutation importance:")
        print(imp.head(15).to_string(index=False))

    (reports / "train_summary.json").write_text(
        json.dumps({
            "dropped_ph_features": dropped_ph,
            "models": models, "grouping": args.grouping,
            "n_groups": int(n_groups), "n_splits": args.n_splits,
            "seed": args.seed, "n_obs": int(len(df)),
            "target": args.target,
            "dilution_floor_log10": DILUTION_FLOOR,
            **results,
        }, indent=2, default=str)
    )
    log.info("wrote reports to %s", reports)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
