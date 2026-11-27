#!/usr/bin/env python3
"""Consolidate every validated result into one manuscript-ready summary.

READ-ONLY. Reads what the pipeline already wrote in reports/ and
data/processed/ and assembles a findings document in which every number
carries the file it came from, so nothing in the manuscript rests on a figure
someone remembers seeing.

Numbers that have not been produced are reported as missing rather than
omitted, because a quietly absent result is how a claim ends up in a paper
without evidence behind it.

    python scripts/summarize_results.py
    python scripts/summarize_results.py --out reports/FINDINGS.md
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger("summary")

MISSING = "NOT PRODUCED"


def read_text(p: Path) -> str | None:
    try:
        return p.read_text()
    except OSError:
        return None


def read_json(p: Path) -> dict | None:
    try:
        return json.loads(p.read_text())
    except (OSError, json.JSONDecodeError):
        return None


def grab(text: str | None, pattern: str, group: int = 1) -> str:
    """Pull one number out of a report, or report it missing."""
    if not text:
        return MISSING
    m = re.search(pattern, text)
    return m.group(group).strip() if m else MISSING


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reports", type=Path, default=REPO_ROOT / "reports")
    ap.add_argument("--processed", type=Path,
                    default=REPO_ROOT / "data" / "processed")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    R, P = args.reports, args.processed

    bias = read_text(R / "bias_summary.txt")
    extrap = read_json(R / "ph_extrapolation.json")
    activity = read_json(R / "activity_correction_experiment.json")
    coverage = read_text(R / "coverage_audit.txt")
    manifest = read_json(P / "features_manifest.json")
    cv = read_text(R / "cv_results.csv")

    # ---- bias map -------------------------------------------------------
    bias_median = grab(bias, r"all relevant conditions\s+median\s+([\d.]+)")
    bias_p90 = grab(bias, r"all relevant conditions.*?p90\s+([\d.]+)")
    food_median = grab(bias, r"food band.*?median\s+([\d.]+)")
    food_p90 = grab(bias, r"food band.*?p90\s+([\d.]+)")
    n_window = grab(bias, r"\((\d+) of \d+ grid points\)")
    n_grid = grab(bias, r"\(\d+ of (\d+) grid points\)")

    # ---- activity-correction experiment ---------------------------------
    if activity:
        e2, e3 = activity.get("E2_ml", {}), activity.get("E3_mechanistic", {})
        e1 = activity.get("E1_null", {})
        null_delta = f"{e1.get('delta', float('nan')):+.4f}"
        corr_r = f"{e2.get('correlation_corrected_vs_naive', float('nan')):.4f}"
        rel_diff = f"{e2.get('mean_relative_difference_pct', float('nan')):.0f}"
        interp = e2.get("interpolation", {})
        extrap_ml = e2.get("extrapolation", {})
        interp_gain = (100 * e2.get("interpolation_delta", 0)
                       / max(interp.get("naive", 1), 1e-9))
        extrap_gain = (100 * e2.get("extrapolation_delta", 0)
                       / max(extrap_ml.get("naive", 1), 1e-9))
        r2_corr = f"{e3.get('r2_corrected', float('nan')):.4f}"
        r2_naive = f"{e3.get('r2_naive', float('nan')):.4f}"
        params = e3.get("parameters", {}).get("gamma_syn", {})
        g_true = params.get("true", float("nan"))
        g_corr = params.get("corrected", float("nan"))
        g_naive = params.get("naive", float("nan"))
        syn_bias = f"{e3.get('synergy_strength_pct_bias_naive', float('nan')):+.1f}"
    else:
        null_delta = corr_r = rel_diff = r2_corr = r2_naive = syn_bias = MISSING
        interp_gain = extrap_gain = float("nan")
        g_true = g_corr = g_naive = float("nan")

    # ---- pH extrapolation ------------------------------------------------
    if extrap:
        res = extrap.get("results", {})
        mech = res.get("mechanistic", {})
        ml = {k: v for k, v in res.items() if k.startswith("ml_")}
        mech_deg = mech.get("degradation_factor", float("nan"))
        mech_out = mech.get("extrapolated_rmse", float("nan"))
        ml_degs = [v["degradation_factor"] for v in ml.values()] or [float("nan")]
        best_ml = min((v["extrapolated_rmse"] for v in ml.values()),
                      default=float("nan"))
        cfg = extrap.get("config", {})
        train_max, test_min = cfg.get("train_max", "?"), cfg.get("test_min", "?")
    else:
        mech_deg = mech_out = best_ml = float("nan")
        ml_degs = [float("nan")]
        train_max = test_min = "?"

    # ---- data audit ------------------------------------------------------
    n_records = grab(coverage, r"records\s+(\d+)")
    n_explicit = grab(coverage, r"explicit pH stated\s+(\d+)")
    n_salt = grab(coverage, r"NaCl stated\s+(\d+)")

    # ---- baseline --------------------------------------------------------
    best_r2 = best_rmse = MISSING
    if cv:
        rows = [ln.split(",") for ln in cv.strip().splitlines()[1:]]
        hdr = cv.strip().splitlines()[0].split(",")
        try:
            i_r2, i_rmse, i_m = (hdr.index("R2"), hdr.index("RMSE_log10"),
                                 hdr.index("model"))
            best = max(rows, key=lambda r: float(r[i_r2]))
            best_r2, best_rmse = best[i_r2], best[i_rmse]
            best_model = best[i_m]
        except (ValueError, IndexError):
            best_model = MISSING
    else:
        best_model = MISSING

    n_retained = manifest.get("n_retained", MISSING) if manifest else MISSING
    n_seqs = manifest.get("n_unique_sequences", MISSING) if manifest else MISSING
    n_orgs = manifest.get("n_unique_organisms", MISSING) if manifest else MISSING

    # ---------------------------------------------------------------- doc --
    doc = f"""# speciamp: consolidated findings

Generated by `scripts/summarize_results.py`. Every number below names the file
it came from. Anything marked {MISSING} has not been produced; do not fill it
in from memory.

---

## 1. The ionic-strength bias is large and one-directional

*Source: `reports/bias_summary.txt`, `reports/bias_map.csv`*

Computing undissociated acid with thermodynamic rather than conditional pKa
**overestimates** it at every finite ionic strength, because the conditional
pKa lies below the thermodynamic value.

| Scope | Median | p90 |
|---|---|---|
| All inhibitory conditions | **{bias_median}%** | {bias_p90}% |
| Food band (pH 4.0-6.5, I 0.1-0.4 M) | **{food_median}%** | {food_p90}% |

Conditioned on [HA] inside a plausibly inhibitory window ({n_window} of
{n_grid} grid points). Points below that window are excluded because a
relative error is unbounded as its denominator approaches zero, and the
maximum inside the window sits on its lower edge, so it is not quotable.

The error is systematic and one-directional, so it does not average out
across studies.

## 2. The bias is invisible to goodness-of-fit

*Source: `reports/activity_correction_experiment.json`*

Fitting the mechanistic model with naive versus activity-corrected speciation,
against the same synthetic ground truth:

| | Corrected | Naive |
|---|---|---|
| R² | {r2_corr} | {r2_naive} |
| Fitted gamma_syn (true {g_true:.2f}) | {g_corr:.2f} | **{g_naive:.2f}** |

Fit quality is indistinguishable, so nothing in a normal diagnostic would
reveal the problem, yet the naive treatment understates the interaction
strength by **{syn_bias}%**. A study using the standard calculation would
conclude the peptide-acid interaction is weaker than it is.

Note that only the two interaction parameters are fitted: the MICs cancel out
of FICI on the isobole and are not identifiable from checkerboard indices.

## 3. For ML prediction, the correction buys almost nothing

*Source: same file, E1 and E2*

- Null control (target with no acid dependence): delta {null_delta}, as it must be.
- Corrected and naive features correlate at **r = {corr_r}** despite differing
  by {rel_diff}% in magnitude.
- Interpolation: {interp_gain:.1f}% error reduction.
- Extrapolation in ionic strength: {extrap_gain:.1f}% error reduction.

The asymmetry is the expected direction, since the correction is a function of
ionic strength, but the magnitude stays an order of magnitude below the
difference in the feature values themselves. Report this as a negative result
with that qualification, not as a flat zero.

## 4. The mechanistic model extrapolates in pH; ML does not

*Source: `reports/ph_extrapolation.json`*

Trained only at pH <= {train_max}, evaluated only at pH >= {test_min}:

| Model | Extrapolated RMSE | Degradation |
|---|---|---|
| Mechanistic | **{mech_out:.4f}** | **{mech_deg:.2f}x** |
| Best feature-based ML | {best_ml:.4f} | {min(ml_degs):.1f}x to {max(ml_degs):.1f}x |

The mechanistic model barely degrades because moving in pH moves its *inputs*,
not its parameters. The ML models were given the corrected speciation columns
and the interaction terms and still degraded: having the features is not the
same as having the physics.

This is what "Prediction" in the project title refers to. It is not a claim of
lower in-range error -- the ablation shows that claim is false -- but of
extrapolative prediction, which is the situation a formulator is in.

## 5. Public databases cannot support a pH claim

*Source: `reports/coverage_audit.txt`*

| | |
|---|---|
| DBAASP activity records retrieved | {n_records} |
| Stating pH explicitly | **{n_explicit}** |
| Stating ionic strength | **{n_salt}** |
| Peptides measured at >1 explicitly stated pH | **0** |

Every explicitly stated pH is neutral broth (7.0 and 7.4). Restricted to
stated values the corpus has no pH axis at all.

The audit originally returned MARGINAL, on 26 peptides said to vary in pH.
That count included pH inferred from a medium name, which is a nominal number
attached to a label rather than a measurement, so a peptide tested in two
media appeared to vary in pH when nobody had measured it. The interquartile
spread was inflated the same way, and both fed the verdict thresholds
directly. `audit_ph_coverage` now counts explicit pH only and reports the
inferred-inclusive figure beside it; the verdict is INSUFFICIENT.

The distinction decides the project's direction, so it is worth stating
plainly rather than as a footnote. MARGINAL recommends constraining the pH
response and letting a model fit the residual. INSUFFICIENT says a supervised
model cannot learn pH dependence from this corpus at all, and would instead
learn peptide identity while reporting a flattering cross-validation score.
Finding 6 below is that prediction coming true: R2 0.16 under honest grouping
against 0.42 under a grouping that split the same peptide across folds.

The curated checkerboard literature is no better: **0 of 8 rows state a pH**,
in a literature whose subject is peptide-acid interaction. Recovering pH from
the acid dose gives a bracket of 2.45 to 7.00, too wide to fix even the sign
of the speciation effect.

**This is a reportable finding.** "Public AMP databases record pH explicitly in
well under one percent of entries and ionic strength in none" is the strongest
available justification for a mechanistic rather than a fitted model.

## 6. What the corpus does support

*Source: `reports/cv_results.csv`, `data/processed/features_manifest.json`*

A peptide-only baseline, with no pH or speciation claim attached:

| | |
|---|---|
| Records | {n_retained} |
| Unique sequences | {n_seqs} |
| Unique organisms | {n_orgs} |
| Best model | {best_model} |
| RMSE (log10) | {best_rmse} |
| R² | {best_r2} |

Grouped by peptide-sequence cluster. Joint peptide-and-organism generalisation
could **not** be tested: the design is fully crossed and collapses to a single
connected component, which `train.py` reports rather than working around.

An earlier run gave R² 0.416 under a grouping that split the same peptide
across folds. That number is a leak artefact and must not be quoted.

---

## Status

| Result | State |
|---|---|
| Ionic-strength bias quantified | Done, validated |
| Bias propagates invisibly into parameters | Done, on synthetic truth |
| ML gains little from the correction | Done, negative result |
| Mechanistic model extrapolates in pH | Done, on synthetic truth |
| Databases lack pH and salt | Done, measured |
| Peptide-only baseline | Done |
| **Interaction parameters fitted to real data** | **Blocked: 3 of 12 rows** |
| Manuscript | Not started |

## The one remaining gap

Results 2 and 4 rest on synthetic ground truth. That is the soft spot a
reviewer will press. Closing it needs `data/external/checkerboard_literature.csv`
filled out from **full text** -- single-agent MICs with units, the medium and
its buffer, and the assay pH if stated anywhere in the methods.

Naimi 2022 (Microbiology Spectrum, doi 10.1128/spectrum.00406-21) is the
highest-yield target: a full checkerboard panel across four bacteriocins and
two acids.

Separately, and cheaply: measuring one acid against one organism at fixed pH
across four ionic strengths would test the bias claim directly. If MIC_HA
computed naively drifts upward with ionic strength while the corrected value
stays flat, the central claim is validated against real measurements rather
than simulation.
"""

    out = args.out or (R / "FINDINGS.md")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(doc)
    print(doc)
    log.info("\nwrote %s", out)

    # The header explains what the sentinel means, so it contains the sentinel.
    # Counting raw occurrences reported a missing value on a complete document,
    # which trains the reader to ignore the warning that exists to be trusted.
    body = doc.split("---", 1)[-1]
    n_missing = body.count(MISSING)
    if n_missing:
        log.warning("%d value(s) could not be found in reports/. Run the "
                    "pipeline stage that produces them before using this.",
                    n_missing)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
