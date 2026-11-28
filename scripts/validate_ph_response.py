#!/usr/bin/env python3
"""Test the predicted pH response against measured MIC series. Nothing is fitted.

The claim being tested
----------------------
The mechanistic model's potency term is

    MIC_peptide = 10 ** (log10_mic_p_ref - alpha * (z - z_ref))

so MIC depends on pH through ONE route: the peptide's net charge z(pH), computed
from residue pKa values and the Gouy-Chapman interfacial shift. The two scalars
set an offset and a scale. They cannot change the SHAPE of the response, and
they cannot change its DIRECTION.

That makes the direction a parameter-free prediction. With alpha > 0, meaning
cationicity helps, a peptide should become less potent -- higher MIC -- as pH
rises and it loses charge. So within any series measured at several pH values,
measured log10 MIC should correlate NEGATIVELY with predicted charge.

Nothing here is fitted to these data. The alternative, fitting a pH response to
21 series and reporting cross-validated error, would be far weaker: this
project has already had to retract numbers that were fitted and then presented
as found. A prediction tested on measurements it never saw is the stronger
claim, and it is the only one these data can support honestly.

What the data allow
-------------------
DBAASP's curator-entered ph field yields 909 usable MIC records across 194
sequences. Within them, 21 peptide-organism pairs carry three or more distinct
pH values in the physiological range, and 83 carry two. Twenty-one series is far
too few to fit a pH model; it is enough to test one.

Each series is evaluated on its own, because MIC magnitude varies by orders of
magnitude between peptides and organisms, and pooling would let a handful of
potent peptides dominate a correlation. The per-series signs are then combined
with an exact binomial test, which asks the only question that matters: does the
direction hold more often than chance?

Usage
-----
    python scripts/validate_ph_response.py
    python scripts/validate_ph_response.py --min-points 2 --keep-extremes
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger("phresp")

FEATURES = REPO_ROOT / "data" / "processed" / "features.csv"
TARGET = "log10_mic_mg_L"
CHARGE = "pep_charge"


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--features", type=Path, default=FEATURES)
    ap.add_argument("--min-points", type=int, default=3,
                    help="distinct pH values required per series (default 3). "
                         "Two points give a slope with no shape and no residual "
                         "degrees of freedom, so they are reported separately "
                         "rather than mixed in")
    ap.add_argument("--keep-extremes", action="store_true",
                    help="keep pH <= 2.5 and >= 10. Excluded by default: no "
                         "organism grows there, so such a record is an "
                         "acid- or alkali-challenge assay rather than a growth "
                         "MIC, and it sits where it has most leverage")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    if not args.features.exists():
        log.error("missing %s", args.features)
        log.error("run: python scripts/build_features.py --structured-ph-only")
        return 1
    d = pd.read_csv(args.features)

    for col in (TARGET, CHARGE, "ph", "sequence", "target_species"):
        if col not in d.columns:
            log.error("features file lacks %r; is this the structured-pH "
                      "dataset?", col)
            return 1
    if "ph_source" in d.columns:
        bad = set(d["ph_source"].unique()) - {"structured"}
        if bad:
            log.error("this dataset contains non-structured pH sources: %s",
                      sorted(bad))
            log.error("rebuild with --structured-ph-only; a pH scraped from a "
                      "note is a robustness annotation, not an assay condition")
            return 1

    log.info("=" * 78)
    log.info("PREDICTED pH RESPONSE vs MEASURED MIC SERIES")
    log.info("=" * 78)
    log.info("  %d records, %d sequences, %d organisms",
             len(d), d["sequence"].nunique(), d["target_species"].nunique())

    if not args.keep_extremes:
        n0 = len(d)
        d = d[(d["ph"] > 2.5) & (d["ph"] < 10.0)].copy()
        log.info("  excluded %d records at pH <= 2.5 or >= 10", n0 - len(d))

    g = d.groupby(["sequence", "target_species"])
    series = [(k, v) for k, v in g if v["ph"].nunique() >= args.min_points]
    pairs2 = sum(1 for _, v in g if v["ph"].nunique() == 2)
    log.info("  %d series with >= %d distinct pH   (%d more have exactly 2)",
             len(series), args.min_points, pairs2)

    if not series:
        log.info("")
        log.info("  Nothing to test. The corpus states pH often enough to")
        log.info("  describe, but not often enough per peptide-organism pair")
        log.info("  to form a response curve.")
        return 0

    log.info("")
    log.info("  Prediction: MIC = 10^(ref - alpha*(z - z_ref)) with alpha > 0,")
    log.info("  so measured log10 MIC should FALL as predicted charge RISES.")
    log.info("  Expected sign of the correlation: NEGATIVE. Nothing is fitted.")
    log.info("")
    log.info("  %-26s %-22s %4s %4s %7s %7s",
             "peptide", "organism", "n", "npH", "r", "rho")
    log.info("  " + "-" * 76)

    rows = []
    for (seq, org), v in series:
        if v[CHARGE].nunique() < 2:
            continue  # charge did not move across the tested pH: no prediction
        r = float(np.corrcoef(v[CHARGE], v[TARGET])[0, 1])
        rho = float(stats.spearmanr(v[CHARGE], v[TARGET]).statistic)
        rows.append({"sequence": seq, "organism": org, "n": int(len(v)),
                     "n_ph": int(v["ph"].nunique()),
                     "ph_min": float(v["ph"].min()), "ph_max": float(v["ph"].max()),
                     "pearson_r": r, "spearman_rho": rho})
        log.info("  %-26s %-22s %4d %4d %+7.3f %+7.3f",
                 str(seq)[:26], str(org)[:22], len(v), v["ph"].nunique(), r, rho)

    if not rows:
        log.info("")
        log.info("  No series had a varying predicted charge, so the model")
        log.info("  makes no directional prediction for any of them.")
        return 0

    res = pd.DataFrame(rows)
    neg = int((res["spearman_rho"] < 0).sum())
    pos = int((res["spearman_rho"] > 0).sum())
    n = neg + pos
    p = stats.binomtest(neg, n, 0.5, alternative="greater").pvalue if n else float("nan")

    log.info("")
    log.info("=" * 78)
    log.info("RESULT")
    log.info("=" * 78)
    log.info("  series tested                 %d", len(res))
    log.info("  direction as predicted        %d", neg)
    log.info("  direction opposite            %d", pos)
    log.info("  median Spearman rho           %+.3f", res["spearman_rho"].median())
    log.info("  exact binomial p (one-sided)  %.4f", p)
    log.info("")
    if n and p < 0.05:
        log.info("  The predicted direction holds more often than chance. The")
        log.info("  pH dependence of MIC follows peptide net charge computed")
        log.info("  from residue pKa values, on data the model was not fitted")
        log.info("  to and has never seen.")
    elif n:
        log.info("  The predicted direction does NOT hold more often than")
        log.info("  chance (p = %.3f on %d series). Report this as it stands.", p, n)
        log.info("  Either charge is not what drives the pH response in this")
        log.info("  corpus, or %d series cannot resolve it. Do not fit the", n)
        log.info("  model to these data and present the fit as a test.")
    log.info("")
    log.info("  Scope. This tests the PEPTIDE half of the model: whether charge")
    log.info("  computed from pKa predicts how potency moves with pH. It says")
    log.info("  nothing about acid speciation, because these are single-agent")
    log.info("  MICs with no organic acid present. The undissociated-acid claim")
    log.info("  still rests on the measured-pKa validation.")

    out = args.out or (REPO_ROOT / "reports" / "ph_response_validation.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "n_series": len(res), "n_as_predicted": neg, "n_opposite": pos,
        "median_spearman": float(res["spearman_rho"].median()),
        "binomial_p_one_sided": float(p),
        "min_points": args.min_points, "kept_extremes": args.keep_extremes,
        "series": rows,
    }, indent=2, default=float))
    res.to_csv(REPO_ROOT / "reports" / "ph_response_series.csv", index=False)
    log.info("")
    log.info("wrote %s", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
