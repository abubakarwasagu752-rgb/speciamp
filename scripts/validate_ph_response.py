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

from speciamp.models.splits import cluster_sequences  # noqa: E402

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
    ap.add_argument("--identity-threshold", type=float, default=0.8,
                    help="sequence identity at which two peptides count as "
                         "the same for independence (default 0.80). Eight of "
                         "the series in this corpus are poly-lysine length "
                         "variants of one peptide against one strain; "
                         "treating them as independent trials inflates the "
                         "test. Set to 1.0 to disable clustering and see the "
                         "uncorrected figure")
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

    # A correlation that is undefined (constant MIC across the series) or
    # exactly zero carries no direction, so it votes neither way and must not
    # be counted among the trials.
    usable = res[res["spearman_rho"].notna() & (res["spearman_rho"] != 0.0)]
    n_undef = int(res["spearman_rho"].isna().sum())
    n_tied = int((res["spearman_rho"] == 0.0).sum())

    # Independence. Series sharing a near-identical peptide are not separate
    # trials: eight of these are poly-lysine length variants of one peptide
    # against one strain, from one study. Cluster by sequence identity, the
    # same criterion the cross-validation splits use, and let each cluster
    # cast one vote -- the median of its series.
    seqs = sorted(usable["sequence"].unique())
    if args.identity_threshold >= 1.0:
        lab = {s: i for i, s in enumerate(seqs)}
    else:
        lab = dict(zip(seqs, cluster_sequences(seqs, threshold=args.identity_threshold),
                       strict=True))
    usable = usable.assign(cluster=usable["sequence"].map(lab))
    per_cluster = usable.groupby("cluster")["spearman_rho"].median()

    neg = int((per_cluster < 0).sum())
    pos = int((per_cluster > 0).sum())
    n = neg + pos
    p = stats.binomtest(neg, n, 0.5, alternative="greater").pvalue if n else float("nan")

    # The uncorrected figure, for contrast only.
    neg_s = int((usable["spearman_rho"] < 0).sum())
    p_series = (stats.binomtest(neg_s, len(usable), 0.5,
                                alternative="greater").pvalue
                if len(usable) else float("nan"))

    log.info("")
    log.info("=" * 78)
    log.info("RESULT")
    log.info("=" * 78)
    log.info("  series computed               %d", len(res))
    if n_undef or n_tied:
        log.info("    undefined (constant MIC)    %d   no direction to vote",
                 n_undef)
        log.info("    exactly zero                %d   no direction to vote",
                 n_tied)
    log.info("  series carrying a direction   %d", len(usable))
    log.info("  independent peptide clusters  %d   <-- the trials",
             len(per_cluster))
    log.info("")
    log.info("  Clustered at %.0f%% sequence identity, one vote per cluster.",
             100 * args.identity_threshold)
    log.info("  Series sharing a near-identical peptide come from one design")
    log.info("  and are not separate tests of the model.")
    log.info("")
    log.info("  direction as predicted        %d of %d clusters", neg, n)
    log.info("  direction opposite            %d", pos)
    log.info("  median Spearman rho           %+.3f",
             float(usable["spearman_rho"].median()))
    log.info("  exact binomial p (one-sided)  %.4f   <-- the result", p)
    log.info("")
    log.info("  Uncorrected, counting each series as a trial: %d of %d, "
             "p = %.4f.", neg_s, len(usable), p_series)
    log.info("  That figure is inflated by pseudoreplication and is shown")
    log.info("  only so the difference is visible. Do not quote it.")
    log.info("")
    if n and p < 0.05:
        log.info("  The predicted direction holds more often than chance. The")
        log.info("  pH dependence of MIC follows peptide net charge computed")
        log.info("  from residue pKa values, on data the model was not fitted")
        log.info("  to and has never seen.")
    elif n:
        log.info("  The predicted direction does NOT hold more often than")
        log.info("  chance (p = %.3f on %d independent clusters). Report this",
                 p, n)
        log.info("  as it stands.")
        log.info("  Either charge is not what drives the pH response in this")
        log.info("  corpus, or %d clusters cannot resolve it. Do not fit the", n)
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
        "n_series_computed": len(res),
        "n_series_with_direction": int(len(usable)),
        "n_undefined": n_undef, "n_tied": n_tied,
        "n_clusters": int(len(per_cluster)),
        "identity_threshold": args.identity_threshold,
        "n_as_predicted": neg, "n_opposite": pos,
        "p_uncorrected_by_series": float(p_series),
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
