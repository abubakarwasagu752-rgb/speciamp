"""Machine-learning pipeline with nested CV and the speciation ablation.

Scope discipline
----------------
ML is used here for the part the mechanism does not determine: baseline
potency of a peptide against an organism. The pH dependence belongs to the
mechanistic model, which has far fewer parameters and extrapolates. Handing
the whole problem to a flexible learner on a few hundred rows would fit
peptide identity and call it pH dependence.

The ablation is the experiment
------------------------------
The headline comparison is ``naive_henderson_hasselbalch`` against
``full_speciation``: identical model, identical splits, identical target,
differing only in whether the acid features carry activity-corrected
thermodynamics. That isolates the contribution of doing the chemistry
properly, which is the paper's central methodological claim. Everything else
in the table is context for that one row.

Scoring
-------
Targets are log10-transformed MICs, so errors are reported in log10 units
(decades). A two-fold dilution series has an intrinsic resolution of
log10(2) = 0.301, so any RMSE near or below ~0.3 is at the measurement floor
and differences below it should not be interpreted. ``DILUTION_FLOOR`` makes
that explicit and the report states it.
"""

from __future__ import annotations

import json
import logging
import warnings
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from .splits import GroupedSplitter, leakage_report

logger = logging.getLogger(__name__)

#: Intrinsic resolution of a two-fold dilution series, in log10 units.
DILUTION_FLOOR = float(np.log10(2.0))


def build_estimator(name: str, seed: int = 0, n_jobs: int = 1, **kw):
    """Construct an estimator by name, with sensible defaults.

    Tree ensembles handle the NaNs that legitimately occur (undefined pI,
    unrecorded logP) natively where possible; linear models need imputation,
    which is applied inside a pipeline so it is fitted on the training fold
    only and cannot leak.
    """
    from sklearn.compose import TransformedTargetRegressor  # noqa: F401
    from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    name = name.lower()
    if name == "ridge":
        return Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
            ("model", Ridge(alpha=kw.get("alpha", 1.0), random_state=seed)),
        ])
    if name == "rf":
        return Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("model", RandomForestRegressor(
                n_estimators=kw.get("n_estimators", 500),
                min_samples_leaf=kw.get("min_samples_leaf", 2),
                random_state=seed, n_jobs=n_jobs)),
        ])
    if name == "gbm":
        return Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("model", GradientBoostingRegressor(
                n_estimators=kw.get("n_estimators", 400),
                learning_rate=kw.get("learning_rate", 0.05),
                max_depth=kw.get("max_depth", 3), random_state=seed)),
        ])
    if name == "xgboost":
        try:
            from xgboost import XGBRegressor
        except ImportError as exc:
            raise ImportError(
                "xgboost not installed; install with pip install '.[ml]'"
            ) from exc
        # XGBoost handles NaN natively, so no imputation step.
        return XGBRegressor(
            n_estimators=kw.get("n_estimators", 600),
            learning_rate=kw.get("learning_rate", 0.05),
            max_depth=kw.get("max_depth", 4),
            subsample=0.8, colsample_bytree=0.8,
            random_state=seed, n_jobs=n_jobs, tree_method="hist",
        )
    if name == "lightgbm":
        try:
            from lightgbm import LGBMRegressor
        except ImportError as exc:
            raise ImportError(
                "lightgbm not installed; install with pip install '.[ml]'"
            ) from exc
        return LGBMRegressor(
            n_estimators=kw.get("n_estimators", 600),
            learning_rate=kw.get("learning_rate", 0.05),
            num_leaves=kw.get("num_leaves", 31),
            random_state=seed, n_jobs=n_jobs, verbose=-1,
        )
    raise ValueError(
        f"unknown model {name!r}; choose from "
        "ridge, rf, gbm, xgboost, lightgbm"
    )


@dataclass
class CVResult:
    """Cross-validated performance of one (model, feature set) combination."""

    model: str
    feature_set: str
    n_features: int
    n_obs: int
    rmse: float
    rmse_std: float
    mae: float
    r2: float
    spearman: float
    fold_rmse: list[float] = field(default_factory=list)
    max_train_test_identity: float = float("nan")
    #: Test rows whose nearest training sequence is at or above the
    #: clustering threshold. Exact, and the figure the leakage warning uses.
    n_leaking_rows: int = 0
    predictions: pd.DataFrame | None = field(default=None, repr=False)

    @property
    def at_measurement_floor(self) -> bool:
        """True when the error is at or below two-fold dilution resolution."""
        return self.rmse <= DILUTION_FLOOR

    def as_row(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "feature_set": self.feature_set,
            "n_features": self.n_features,
            "n_obs": self.n_obs,
            "RMSE_log10": round(self.rmse, 4),
            "RMSE_sd": round(self.rmse_std, 4),
            "MAE_log10": round(self.mae, 4),
            "R2": round(self.r2, 4),
            "Spearman": round(self.spearman, 4),
            "at_dilution_floor": self.at_measurement_floor,
            "max_leak_identity": round(self.max_train_test_identity, 3),
            "n_leaking_rows": self.n_leaking_rows,
            # Per-fold errors, kept so that two feature sets can be compared
            # as a PAIRED test across identical folds rather than by eyeballing
            # the difference of two aggregate numbers.
            "fold_rmse": json.dumps([round(v, 6) for v in self.fold_rmse]),
        }


def cross_validate(
    X: pd.DataFrame,
    y: Sequence[float],
    groups: np.ndarray,
    model: str = "xgboost",
    feature_set: str = "custom",
    features: Sequence[str] | None = None,
    n_splits: int = 5,
    seed: int = 0,
    n_jobs: int = 1,
    sequences: Sequence[str] | None = None,
    **model_kw,
) -> CVResult:
    """Grouped cross-validation of one model on one feature set."""
    from scipy.stats import spearmanr
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

    feats = list(features) if features is not None else [
        c for c in X.columns if X[c].dtype.kind in "fiub"
    ]
    missing = [f for f in feats if f not in X.columns]
    if missing:
        raise KeyError(f"feature set {feature_set!r} missing columns: {missing}")

    Xv = X[feats]
    yv = np.asarray(y, dtype=float)
    splitter = GroupedSplitter(n_splits=n_splits, seed=seed)

    oof = np.full(len(yv), np.nan)
    fold_rmse: list[float] = []
    max_identity = 0.0
    n_leaking = 0

    for train_idx, test_idx in splitter.split(groups):
        est = build_estimator(model, seed=seed, n_jobs=n_jobs, **model_kw)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            est.fit(Xv.iloc[train_idx], yv[train_idx])
            pred = est.predict(Xv.iloc[test_idx])
        oof[test_idx] = pred
        fold_rmse.append(float(np.sqrt(mean_squared_error(yv[test_idx], pred))))

        if sequences is not None:
            rep = leakage_report(sequences, train_idx, test_idx)
            v = float(rep["max_identity"])
            if np.isfinite(v):
                max_identity = max(max_identity, v)
            n_leaking += int(rep["n_above_threshold"])

    mask = ~np.isnan(oof)
    rho = float(spearmanr(yv[mask], oof[mask]).statistic) if mask.sum() > 2 else np.nan

    return CVResult(
        model=model,
        feature_set=feature_set,
        n_features=len(feats),
        n_obs=int(mask.sum()),
        rmse=float(np.sqrt(mean_squared_error(yv[mask], oof[mask]))),
        rmse_std=float(np.std(fold_rmse)),
        mae=float(mean_absolute_error(yv[mask], oof[mask])),
        r2=float(r2_score(yv[mask], oof[mask])),
        spearman=rho,
        fold_rmse=fold_rmse,
        max_train_test_identity=(max_identity if (sequences is not None
                                                  and max_identity > 0)
                                 else float("nan")),
        n_leaking_rows=n_leaking,
        predictions=pd.DataFrame({"y_true": yv[mask], "y_pred": oof[mask]}),
    )


def run_ablation(
    X: pd.DataFrame,
    y: Sequence[float],
    groups: np.ndarray,
    ablation_sets: dict[str, Sequence[str]],
    models: Sequence[str] = ("ridge", "xgboost"),
    n_splits: int = 5,
    seed: int = 0,
    n_jobs: int = 1,
    sequences: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Run every (model, feature set) pair and return the ablation table."""
    rows: list[dict[str, Any]] = []
    for model in models:
        for set_name, feats in ablation_sets.items():
            available = [f for f in feats if f in X.columns]
            if len(available) < len(feats):
                logger.warning(
                    "feature set %r: %d of %d columns present; running on what "
                    "is available", set_name, len(available), len(feats)
                )
            if not available:
                logger.error("feature set %r has no usable columns; skipped", set_name)
                continue
            try:
                res = cross_validate(
                    X, y, groups, model=model, feature_set=set_name,
                    features=available, n_splits=n_splits, seed=seed,
                    n_jobs=n_jobs, sequences=sequences,
                )
                rows.append(res.as_row())
                logger.info("%-10s %-34s RMSE=%.4f R2=%.4f",
                            model, set_name, res.rmse, res.r2)
            except Exception as exc:  # noqa: BLE001
                logger.error("%s / %s failed: %s", model, set_name, exc)
    return pd.DataFrame(rows)


def _paired_fold_comparison(
    row_a: pd.Series, row_b: pd.Series
) -> tuple[float, float | None, str]:
    """Compare two feature sets as a paired test across identical folds.

    Returns ``(delta, p_value, verdict)`` where delta = RMSE(a) - RMSE(b), so
    positive means b is better.

    Pairing is the right comparison here: both feature sets were evaluated on
    the same folds with the same seed, so fold-to-fold difficulty is a shared
    nuisance that pairing removes. Comparing two aggregate RMSEs against the
    dilution floor instead -- as an earlier version of this function did -- is
    a category error: the floor bounds how precisely a single MIC can be
    measured, not how small a difference between two models can be resolved
    when both are averaged over hundreds of measurements.
    """
    try:
        fa = np.asarray(json.loads(row_a["fold_rmse"]), dtype=float)
        fb = np.asarray(json.loads(row_b["fold_rmse"]), dtype=float)
    except (KeyError, TypeError, ValueError):
        delta = float(row_a["RMSE_log10"] - row_b["RMSE_log10"])
        return delta, None, "per-fold errors unavailable; no significance test"

    delta = float(fa.mean() - fb.mean())
    if len(fa) != len(fb) or len(fa) < 3:
        return delta, None, "too few folds for a paired test"

    diff = fa - fb
    if np.allclose(diff, 0):
        return delta, 1.0, "identical across every fold"

    from scipy import stats

    try:
        p = float(stats.ttest_rel(fa, fb).pvalue)
    except Exception:  # noqa: BLE001
        return delta, None, "paired test failed"

    n_better = int((diff > 0).sum())
    if delta <= 0:
        verdict = (f"NOT an improvement (worse in {len(fa) - n_better}/{len(fa)} "
                   f"folds, paired p={p:.3f})")
    elif p < 0.05:
        verdict = (f"improvement is consistent (better in {n_better}/{len(fa)} "
                   f"folds, paired p={p:.3f})")
    else:
        verdict = (f"improvement is NOT statistically distinguishable from fold "
                   f"noise (better in {n_better}/{len(fa)} folds, paired p={p:.3f})")
    return delta, p, verdict


def interpret_ablation(table: pd.DataFrame) -> str:
    """Turn the ablation table into the claim it does or does not support.

    Each comparison is a paired test across identical folds, and the relative
    error reduction is reported alongside the absolute one, because a 0.13
    log10 gain means something very different at RMSE 0.42 than at RMSE 4.2.
    """
    if table.empty:
        return "No ablation results to interpret."

    lines = ["Ablation interpretation", "=" * 70]
    for model, grp in table.groupby("model"):
        g = grp.set_index("feature_set")
        lines.append(f"\n{model}:")

        for label, key in [
            ("peptide alone", "peptide_only"),
            ("+ pH only", "peptide_plus_pH"),
            ("+ peptide charge, no acid", "peptide_charge_no_acid"),
            ("+ acid, literature H-H", "acid_naive"),
            ("+ acid, activity-corrected", "acid_corrected"),
            ("+ full speciation", "full_speciation"),
            ("+ mechanistic interactions", "full_speciation_plus_interaction"),
        ]:
            if key in g.index:
                lines.append(f"  {label:<32} RMSE {float(g.loc[key, 'RMSE_log10']):.4f}")

        from ..features import ABLATION_COMPARISONS

        for title, a, b, note in ABLATION_COMPARISONS:
            if a not in g.index or b not in g.index:
                continue
            delta, _p, verdict = _paired_fold_comparison(g.loc[a], g.loc[b])
            base = float(g.loc[a, "RMSE_log10"])
            rel = 100.0 * delta / base if base > 0 else float("nan")
            lines.append(f"\n  {title}:")
            lines.append(f"    delta RMSE = {delta:+.4f} log10 "
                         f"({rel:+.1f}% relative)")
            lines.append(f"    {verdict}")
            lines.append(f"    ({note})")

        floored = g[g["at_dilution_floor"]] if "at_dilution_floor" in g else None
        if floored is not None and len(floored):
            lines.append(
                f"\n  Note: {len(floored)} feature set(s) reached RMSE at or below "
                f"two-fold dilution resolution ({DILUTION_FLOOR:.3f} log10). "
                "At that point the model is as accurate as the assay, and further "
                "gains cannot be verified against this data."
            )

    # Judge leakage on the COUNT of leaking test rows, which leakage_report
    # computes exactly, not on max_leak_identity. That column is NaN whenever
    # nothing crossed the threshold, because the exact maximum below it is
    # never computed and must not be invented.
    if "n_leaking_rows" in table and table["n_leaking_rows"].fillna(0).max() > 0:
        worst = int(table["n_leaking_rows"].fillna(0).max())
        leak = table["max_leak_identity"].dropna() if "max_leak_identity" in table else []
        detail = f" (maximum identity {leak.max():.2f})" if len(leak) else ""
        lines += ["", f"WARNING: {worst} test row(s) share a sequence with "
                      f"training data above the clustering threshold{detail}. "
                      "The splits are leaking and these scores are optimistic."]
    return "\n".join(lines)


def feature_importance(
    X: pd.DataFrame,
    y: Sequence[float],
    groups: np.ndarray,
    features: Sequence[str],
    model: str = "xgboost",
    seed: int = 0,
    n_jobs: int = 1,
    n_repeats: int = 10,
) -> pd.DataFrame:
    """Permutation importance computed out-of-fold.

    Permutation rather than impurity-based importance, because impurity
    importance is biased toward high-cardinality continuous features -- which
    is exactly what our speciation columns are, so the bias would flatter
    precisely the conclusion under test.
    """
    from sklearn.inspection import permutation_importance

    feats = [f for f in features if f in X.columns]
    splitter = GroupedSplitter(n_splits=5, seed=seed)
    train_idx, test_idx = next(iter(splitter.split(groups)))

    est = build_estimator(model, seed=seed, n_jobs=n_jobs)
    yv = np.asarray(y, dtype=float)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        est.fit(X[feats].iloc[train_idx], yv[train_idx])
        imp = permutation_importance(
            est, X[feats].iloc[test_idx], yv[test_idx],
            n_repeats=n_repeats, random_state=seed, n_jobs=n_jobs,
        )

    return (
        pd.DataFrame({
            "feature": feats,
            "importance_mean": imp.importances_mean,
            "importance_std": imp.importances_std,
        })
        .sort_values("importance_mean", ascending=False)
        .reset_index(drop=True)
    )
