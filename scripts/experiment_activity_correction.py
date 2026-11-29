#!/usr/bin/env python3
"""Does activity-corrected speciation actually matter? A controlled experiment.

This script exists because the honest answer turned out to be "it depends what
you are doing", and that nuance is the paper's main result.

Three controlled experiments on synthetic data with known ground truth:

E1  Null control. Target has no acid dependence at all. Any apparent
    "improvement from speciation" here is an artefact of the ablation design.
    This caught a real flaw in an earlier design, where the comparison bundled
    peptide-charge and environment features in with the acid features and
    reported a ~30% improvement on a target that did not depend on acid.

E2  ML prediction. Target genuinely depends on activity-corrected undissociated
    acid. Does giving a feature-based model the corrected feature instead of
    the naive one improve held-out error, under interpolation and under
    ionic-strength extrapolation?

E3  Mechanistic inference. Same ground truth, but fit the few-parameter
    mechanistic model with corrected versus naive speciation and compare the
    recovered PARAMETERS, not the fit quality.

The headline finding is that E2 and E3 disagree, and that disagreement is the
scientific contribution: the correction barely changes how well you fit, but it
substantially changes what you conclude.

Usage
-----
    python scripts/experiment_activity_correction.py
    python scripts/experiment_activity_correction.py --out reports/
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import warnings
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

import numpy as np  # noqa: E402

from speciamp.features import Condition, featurise  # noqa: E402
from speciamp.models import MechanisticInteractionModel, MechanisticParams  # noqa: E402
from speciamp.models.ml import build_estimator  # noqa: E402
from speciamp.peptide.library import PEPTIDES  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger("experiment")

NOISE = 0.15
SEED = 0


def _design(acids=("lactic", "acetic", "citric"),
            nacl=(0.02, 0.05, 0.1, 0.2, 0.4, 0.6)):
    conds = []
    for pep in [n for n, p in PEPTIDES.items() if p.sequence]:
        for acid in acids:
            for ph in [4.0, 4.5, 5.0, 5.5, 6.0, 6.5, 7.0]:
                for salt in nacl:
                    conds.append(Condition(
                        peptide=pep, acid=acid, pH=ph, acid_total_M=0.05,
                        fraction_as_salt=0.5, nacl_M=salt,
                        target_group="gram_positive"))
    X = featurise(conds, warn_unverified=False)
    X["sequence"] = [PEPTIDES[c.peptide].sequence for c in conds]
    X["nacl"] = [c.nacl_M for c in conds]
    return X


def _rmse(X, y, feats, train, test, model="ridge"):
    from sklearn.metrics import mean_squared_error
    est = build_estimator(model, seed=SEED)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        est.fit(X[feats].iloc[train], y[train])
        pred = est.predict(X[feats].iloc[test])
    return float(np.sqrt(mean_squared_error(y[test], pred)))


def experiment_1_null(X) -> dict:
    """Target with no acid dependence: the ablation must report nothing."""
    rng = np.random.default_rng(SEED)
    y = (1.5 + 0.5 * X["pep_gravy"] - 0.3 * X["pep_charge"]
         + rng.normal(0, NOISE, len(X))).to_numpy()

    base = ["pep_length", "pep_gravy", "pep_hydrophobic_moment",
            "pep_charge", "pH", "nacl_M"]
    rng2 = np.random.default_rng(1)
    perm = rng2.permutation(len(X))
    tr, te = perm[: int(0.7 * len(X))], perm[int(0.7 * len(X)):]

    naive = _rmse(X, y, base + ["acid_undissoc_M_ideal"], tr, te)
    corr = _rmse(X, y, base + ["acid_undissoc_M"], tr, te)
    return {"naive_rmse": naive, "corrected_rmse": corr, "delta": naive - corr}


def experiment_2_ml(X) -> dict:
    """Target depends on corrected acid. Does the ML model need to be told?"""
    rng = np.random.default_rng(SEED)
    y = (1.5 + 0.5 * X["pep_gravy"] - 0.3 * X["pep_charge"]
         - 40.0 * X["acid_undissoc_M"] + rng.normal(0, NOISE, len(X))).to_numpy()

    base = ["pep_length", "pep_gravy", "pep_hydrophobic_moment",
            "pep_charge", "pH", "nacl_M"]
    naive_f = base + ["acid_undissoc_M_ideal"]
    corr_f = base + ["acid_undissoc_M"]

    corr_coef = float(np.corrcoef(X["acid_undissoc_M"],
                                  X["acid_undissoc_M_ideal"])[0, 1])
    rel_diff = float(np.mean(
        np.abs(X["acid_undissoc_M"] - X["acid_undissoc_M_ideal"])
        / X["acid_undissoc_M_ideal"]) * 100)

    idx = np.arange(len(X))
    rng2 = np.random.default_rng(1)
    perm = rng2.permutation(idx)
    tr, te = perm[: int(0.7 * len(idx))], perm[int(0.7 * len(idx)):]
    interp = {"naive": _rmse(X, y, naive_f, tr, te),
              "corrected": _rmse(X, y, corr_f, tr, te)}

    # Extrapolation: train at low ionic strength, test at high. If the model
    # were merely interpolating the correction from nacl_M, this should break it.
    tr2 = idx[X["nacl"].to_numpy() <= 0.1]
    te2 = idx[X["nacl"].to_numpy() >= 0.4]
    extrap = {"naive": _rmse(X, y, naive_f, tr2, te2),
              "corrected": _rmse(X, y, corr_f, tr2, te2)}

    return {
        "correlation_corrected_vs_naive": corr_coef,
        "mean_relative_difference_pct": rel_diff,
        "interpolation": interp,
        "interpolation_delta": interp["naive"] - interp["corrected"],
        "extrapolation": extrap,
        "extrapolation_delta": extrap["naive"] - extrap["corrected"],
        "n_train_extrap": int(len(tr2)), "n_test_extrap": int(len(te2)),
    }


def experiment_3_mechanistic() -> dict:
    """Same ground truth, but compare recovered parameters rather than fit."""
    rng = np.random.default_rng(SEED)
    conds, pep_conc = [], []
    for pep in ["nisin_A", "nisin_Z", "clavanin_A", "pediocin_PA1"]:
        for acid in ["lactic", "acetic"]:
            for ph in [4.0, 4.5, 5.0, 5.5, 6.0, 6.5, 7.0]:
                for c in [0.01, 0.05]:
                    for salt in [0.05, 0.2, 0.5]:
                        for pc in [5e-7, 2e-6]:
                            conds.append(Condition(
                                peptide=pep, acid=acid, pH=ph, acid_total_M=c,
                                fraction_as_salt=0.5, nacl_M=salt,
                                target_group="gram_positive"))
                            pep_conc.append(pc)
    X = featurise(conds, warn_unverified=False)
    X["pep_conc_M"] = pep_conc

    true = MechanisticParams(log10_mic_p_ref=-5.0, alpha=0.25,
                             log10_mic_ha=-2.30, gamma_syn=15.0,
                             gamma_ant=0.5, z_ref=3.0)
    gen = MechanisticInteractionModel(params=true)
    anion_frac = (X["acid_free_anion_M"].to_numpy()
                  / np.clip(X["acid_total_M"].to_numpy(), 1e-30, None))
    y = np.exp(gen.predict_log_fici(
        X["acid_undissoc_frac"].to_numpy(), anion_frac,
        X["pep_charge"].to_numpy(),
    ) + rng.normal(0, 0.08, len(X)))

    model_corr = MechanisticInteractionModel()
    res_corr = model_corr.fit(X, y)

    Xn = X.copy()
    Xn["acid_undissoc_M"] = X["acid_undissoc_M_ideal"]
    Xn["acid_undissoc_frac"] = X["acid_undissoc_frac_ideal"]
    model_naive = MechanisticInteractionModel()
    res_naive = model_naive.fit(Xn, y)

    # A fitted parameter without an interval is not a result. Reported for
    # both fits so that the bias can be read against the uncertainty on it:
    # a shift that sits inside the interval is not evidence of anything.
    ci_corr = res_corr.confidence_intervals(0.95)
    ci_naive = res_naive.confidence_intervals(0.95)
    se_corr = res_corr.standard_errors()
    se_naive = res_naive.standard_errors()

    params = {}
    for k in ("gamma_syn", "gamma_ant"):
        params[k] = {
            "true": getattr(true, k),
            "corrected": getattr(res_corr.params, k),
            "corrected_se": se_corr.get(k),
            "corrected_ci95": list(ci_corr[k]) if k in ci_corr else None,
            "naive": getattr(res_naive.params, k),
            "naive_se": se_naive.get(k),
            "naive_ci95": list(ci_naive[k]) if k in ci_naive else None,
            "naive_abs_error": abs(getattr(res_naive.params, k) - getattr(true, k)),
            # Does the naive fit's interval exclude the truth? That is the
            # sharp form of the claim: not merely biased, but inconsistent
            # with the value that generated the data.
            "naive_ci_excludes_truth": (
                bool(not (ci_naive[k][0] <= getattr(true, k) <= ci_naive[k][1]))
                if k in ci_naive else None),
        }

    # On the isobole the MICs cancel out of FICI, so the quantity that carries
    # the bias is the interaction strength itself.
    # NOTE: log10_mic_ha is NOT in DEFAULT_FREE. On the isobole the MICs cancel
    # out of FICI, so they are not identifiable from checkerboard indices and
    # fit() leaves them at their initial values. An earlier version of this
    # script reported 10**log10_mic_ha as an "inferred MIC" and quoted a +99.5%
    # error, which was simply the untouched default compared against the truth.
    # The identifiable quantity, and the one that carries the bias, is the
    # interaction strength.
    syn_bias = (100 * (res_naive.params.gamma_syn - true.gamma_syn)
                / true.gamma_syn)

    return {
        "r2_corrected": res_corr.r2, "r2_naive": res_naive.r2,
        "n_obs": res_corr.n_obs,
        "residual_dof": res_corr.n_obs - res_corr.n_free,
        "parameters": params,
        "fitted_parameters": list(MechanisticInteractionModel.DEFAULT_FREE),
        "synergy_strength_pct_bias_naive": syn_bias,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    out = Path(args.out or os.environ.get("SPECIAMP_DATA", REPO_ROOT)) / "reports"
    out.mkdir(parents=True, exist_ok=True)

    log.info("Building design matrix...")
    X = _design()
    log.info("  %d conditions\n", len(X))

    log.info("=" * 72)
    log.info("E1  NULL CONTROL -- target has no acid dependence")
    log.info("=" * 72)
    e1 = experiment_1_null(X)
    log.info("  naive      RMSE %.4f", e1["naive_rmse"])
    log.info("  corrected  RMSE %.4f", e1["corrected_rmse"])
    log.info("  delta      %+.4f  -> must be ~0; anything else is an artefact\n",
             e1["delta"])

    log.info("=" * 72)
    log.info("E2  ML PREDICTION -- target DOES depend on corrected acid")
    log.info("=" * 72)
    e2 = experiment_2_ml(X)
    log.info("  corr(corrected, naive)        %.5f", e2["correlation_corrected_vs_naive"])
    log.info("  mean relative difference      %.1f%%", e2["mean_relative_difference_pct"])
    log.info("  interpolation   naive %.4f | corrected %.4f | delta %+.4f",
             e2["interpolation"]["naive"], e2["interpolation"]["corrected"],
             e2["interpolation_delta"])
    log.info("  extrapolation   naive %.4f | corrected %.4f | delta %+.4f",
             e2["extrapolation"]["naive"], e2["extrapolation"]["corrected"],
             e2["extrapolation_delta"])
    log.info("  (extrapolation trains at I<=0.1 and tests at I>=0.4)\n")

    log.info("=" * 72)
    log.info("E3  MECHANISTIC INFERENCE -- same truth, compare PARAMETERS")
    log.info("=" * 72)
    e3 = experiment_3_mechanistic()
    log.info("  R2  corrected %.4f | naive %.4f  (indistinguishable)",
             e3["r2_corrected"], e3["r2_naive"])
    log.info("  %-20s%9s%11s%11s", "parameter", "true", "corrected", "naive")
    for k, v in e3["parameters"].items():
        log.info("  %-20s%9.3f%11.3f%11.3f", k, v["true"], v["corrected"], v["naive"])
    log.info("\n  Fitted parameters: %s", ", ".join(e3["fitted_parameters"]))
    log.info("  (the MICs cancel out of FICI on the isobole, so they are not")
    log.info("   identifiable from checkerboard indices and are not fitted here)")
    log.info("\n  Synergy strength bias under naive H-H: %+.1f%%\n",
             e3["synergy_strength_pct_bias_naive"])

    verdict = f"""
{'=' * 72}
CONCLUSION
{'=' * 72}

For ML prediction, activity correction buys almost nothing.
  The corrected and naive undissociated-acid features correlate at
  r = {e2['correlation_corrected_vs_naive']:.4f} despite differing by
  {e2['mean_relative_difference_pct']:.0f}% in magnitude. The correction is a smooth,
  near-monotonic function of pH and ionic strength, both of which the model
  already has, so a flexible learner reconstructs it implicitly.

    interpolation   {100 * e2['interpolation_delta'] / e2['interpolation']['naive']:5.1f}% error reduction
    extrapolation   {100 * e2['extrapolation_delta'] / e2['extrapolation']['naive']:5.1f}% error reduction (train I<=0.1, test I>=0.4)

  Note the asymmetry rather than rounding it to zero. Within the sampled range
  the correction is worth about one percent, i.e. nothing. Extrapolating in
  ionic strength it is worth about ten percent, which is real but still an
  order of magnitude smaller than the {e2['mean_relative_difference_pct']:.0f}% difference in the feature
  values themselves. That is the expected direction -- the correction IS a
  function of ionic strength, so leaving the sampled range is where it should
  start to matter -- but the effect stays modest. Reported as a negative
  result with that qualification, not as a flat zero.

For mechanistic inference, activity correction matters a great deal.
  Fit quality is identical (R2 {e3['r2_corrected']:.4f} vs {e3['r2_naive']:.4f}), so goodness-of-fit
  gives no warning. But the naive treatment understates the fitted synergy
  strength by {abs(e3['synergy_strength_pct_bias_naive']):.0f}% ({e3['parameters']['gamma_syn']['naive']:.2f} against a true {e3['parameters']['gamma_syn']['true']:.2f}),
  while the activity-corrected fit recovers it to {e3['parameters']['gamma_syn']['corrected']:.2f}.

The implication for the paper:
  The claim is NOT "our features predict better". It is that computing
  undissociated acid with thermodynamic pKa biases the mechanistic parameters
  derived from it, invisibly, because the fit still looks good. A study using
  the standard calculation would conclude the peptide-acid interaction is
  weaker than it is.
"""
    log.info(verdict)

    (out / "activity_correction_experiment.json").write_text(
        json.dumps({"E1_null": e1, "E2_ml": e2, "E3_mechanistic": e3},
                   indent=2, default=float)
    )
    (out / "activity_correction_verdict.txt").write_text(verdict)
    log.info("Wrote results to %s", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
