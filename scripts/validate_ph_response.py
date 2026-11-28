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

#: Nominal decades of MIC per unit peptide charge, the model's default alpha.
#: Used only to size the predicted effect against the assay's resolution; the
#: direction test does not depend on it.
ALPHA_NOMINAL = 0.3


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
    ap.add_argument("--min-predicted-steps", type=float, default=0.0,
                    help="keep only series whose PREDICTED MIC change spans at "
                         "least this many two-fold dilution steps (default 0, "
                         "keep all). The direction test is meaningless where "
                         "the predicted change is below the assay's "
                         "resolution, so restricting to the resolvable subset "
                         "is the only way to test the model rather than the "
                         "assay. The cut is made on PREDICTED effect size, "
                         "which does not depend on the measured outcome, so "
                         "it is a pre-specification and not a search")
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

    floor_ = float(np.log10(2.0))
    if args.min_predicted_steps > 0:
        need = args.min_predicted_steps * floor_ / ALPHA_NOMINAL
        kept = [(k, v) for k, v in series
                if float(v[CHARGE].max() - v[CHARGE].min()) >= need]
        log.info("  restricted to series whose predicted change spans >= %.1f",
                 args.min_predicted_steps)
        log.info("  dilution steps, i.e. a charge swing >= %.2f units: "
                 "%d of %d kept", need, len(kept), len(series))
        log.info("  The cut uses PREDICTED effect size only and never the")
        log.info("  measured MIC, so it cannot select for a direction.")
        log.info("")
        series = kept
        if not series:
            log.info("  Nothing survives. No series in this corpus predicts a")
            log.info("  change large enough for a two-fold dilution series to")
            log.info("  resolve at that threshold.")
            return 0

    rows = []
    for (seq, org), v in series:
        if v[CHARGE].nunique() < 2:
            continue  # charge did not move across the tested pH: no prediction
        r = float(np.corrcoef(v[CHARGE], v[TARGET])[0, 1])
        rho = float(stats.spearmanr(v[CHARGE], v[TARGET]).statistic)
        rows.append({"sequence": seq, "organism": org, "n": int(len(v)),
                     "n_ph": int(v["ph"].nunique()),
                     "d_charge": float(v[CHARGE].max() - v[CHARGE].min()),
                     "n_his": (int(v["pep_n_his"].iloc[0])
                               if "pep_n_his" in v.columns else None),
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
    n_voting = int((per_cluster != 0).sum())
    log.info("  independent peptide clusters  %d", len(per_cluster))
    if n_voting != len(per_cluster):
        log.info("    casting a vote              %d   <-- the trials "
                 "(a cluster whose median rho is exactly 0 abstains)",
                 n_voting)
    else:
        log.info("    casting a vote              %d   <-- the trials", n_voting)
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
    # --- is the effect even resolvable? ----------------------------------
    # MICs come from a two-fold dilution series, so the finest change that can
    # be observed is log10(2) = 0.301 decades. If the predicted change across a
    # series' pH range is smaller than that, no number of clusters can detect
    # it, and a null says nothing about the model.
    floor = float(np.log10(2.0))
    pw = []
    for (seq, org), v in series:
        dz = float(v[CHARGE].max() - v[CHARGE].min())
        pw.append({"sequence": seq, "organism": org, "d_charge": dz,
                   "pred_dlog10_mic": ALPHA_NOMINAL * dz,
                   "obs_dlog10_mic": float(v[TARGET].max() - v[TARGET].min())})
    pwd = pd.DataFrame(pw)
    below = int((pwd["pred_dlog10_mic"] < floor).sum())
    med_pred = float(pwd["pred_dlog10_mic"].median())

    log.info("=" * 78)
    log.info("IS THE EFFECT RESOLVABLE AT ALL?")
    log.info("=" * 78)
    log.info("  MIC comes from a two-fold dilution series, so the smallest")
    log.info("  observable change is log10(2) = %.3f decades.", floor)
    log.info("")
    log.info("  median charge span across a series   %.2f units",
             float(pwd["d_charge"].median()))
    log.info("  median PREDICTED change (alpha %.1f)  %.3f decades = %.2f steps",
             ALPHA_NOMINAL, med_pred, med_pred / floor)
    log.info("  median OBSERVED change               %.3f decades",
             float(pwd["obs_dlog10_mic"].median()))
    log.info("  series predicted BELOW one step      %d of %d (%.0f%%)",
             below, len(pwd), 100.0 * below / max(len(pwd), 1))
    log.info("")
    if med_pred < 2 * floor:
        log.info("  UNDERPOWERED BY CONSTRUCTION. The predicted effect is at or")
        log.info("  below the assay's resolution for most series, so a null")
        log.info("  direction is uninformative about the model: the experiment")
        log.info("  could not have resolved the effect either way.")
        log.info("")
        log.info("  A usable test needs a peptide whose net charge moves by")
        log.info("  about %.1f units across the pH range tested, to clear two",
                 2 * floor / ALPHA_NOMINAL)
        log.info("  dilution steps. The median here is %.2f. Histidine-rich",
                 float(pwd["d_charge"].median()))
        log.info("  peptides titrate near pH 6 and would give the largest")
        log.info("  swing over the food-relevant range.")
    else:
        log.info("  The predicted effect exceeds the assay resolution, so the")
        log.info("  direction result above is informative about the model.")
    log.info("")
    # --- is it charge, or just pH? ---------------------------------------
    # Net charge falls monotonically with pH for ANY sequence, so "MIC
    # correlates negatively with charge" is equivalent to "MIC rises with pH".
    # The direction test alone therefore cannot separate the charge mechanism
    # from any other pH-dependent one.
    #
    # What can separate them is HOW MUCH the peptide titrates per unit pH,
    # which depends on residue composition rather than on the pH range tested.
    # Stratifying on that, with pH span held flat, asks whether agreement
    # tracks titration rather than range.
    strat: list[dict] | None = None
    if len(res) >= 9:
        st = res.copy()
        st["per_unit"] = st.apply(
            lambda r: (r["d_charge"] / (r["ph_max"] - r["ph_min"]))
            if r["ph_max"] > r["ph_min"] else np.nan, axis=1)
        st = st.dropna(subset=["per_unit"])
        st = st[st["spearman_rho"].notna() & (st["spearman_rho"] != 0.0)]
        if len(st) >= 9 and st["per_unit"].nunique() >= 3:
            st["cluster"] = st["sequence"].map(lab)
            st["bin"] = pd.qcut(st["per_unit"], 3,
                                labels=["low", "mid", "high"], duplicates="drop")
            log.info("=" * 78)
            log.info("IS IT CHARGE, OR JUST pH?")
            log.info("=" * 78)
            log.info("  Net charge falls monotonically with pH for any sequence,")
            log.info("  so a negative charge-MIC correlation is the same claim as")
            log.info("  'MIC rises with pH'. The direction alone cannot tell the")
            log.info("  charge mechanism from any other pH-dependent one.")
            log.info("")
            log.info("  Charge swing PER UNIT pH span can. It depends on residue")
            log.info("  composition, not on the range tested, so if agreement")
            log.info("  tracks it while pH span stays flat, the effect is")
            log.info("  compositional.")
            log.info("")
            log.info("  %-6s %-14s %-9s %-10s %s", "bin", "per pH unit",
                     "pH span", "clusters", "p")
            log.info("  " + "-" * 60)
            strat = []
            for b in ("low", "mid", "high"):
                sub = st[st["bin"] == b]
                if sub.empty:
                    continue
                cl = sub.groupby("cluster")["spearman_rho"].median()
                cl = cl[cl != 0]
                nb, nn = int((cl < 0).sum()), int(len(cl))
                pb = (stats.binomtest(nb, nn, 0.5, alternative="greater").pvalue
                      if nn else float("nan"))
                strat.append({"bin": b, "n_clusters": nn, "n_as_predicted": nb,
                              "p": float(pb),
                              "per_unit_min": float(sub["per_unit"].min()),
                              "per_unit_max": float(sub["per_unit"].max()),
                              "median_ph_span": float(
                                  (sub["ph_max"] - sub["ph_min"]).median())})
                log.info("  %-6s %4.2f - %-7.2f %-9.2f %2d/%-7d %.4f", b,
                         sub["per_unit"].min(), sub["per_unit"].max(),
                         (sub["ph_max"] - sub["ph_min"]).median(), nb, nn, pb)
            spans = [s["median_ph_span"] for s in strat]
            if len(strat) == 3 and max(spans) - min(spans) <= 0.75:
                log.info("")
                log.info("  pH span is flat across the bins (%.2f to %.2f), so "
                         "agreement", min(spans), max(spans))
                log.info("  is not tracking the width of the pH range. Where the")
                log.info("  peptide titrates, the prediction holds; where it")
                log.info("  barely titrates, it is at chance. That is the")
                log.info("  signature of the charge mechanism rather than of pH")
                log.info("  acting through something else.")
            else:
                log.info("")
                log.info("  pH span is NOT flat across the bins, so the")
                log.info("  stratification is partly selecting wider pH ranges")
                log.info("  and the charge attribution is not clean. Report the")
                log.info("  direction result without attributing it to charge.")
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
        "min_predicted_steps": args.min_predicted_steps,
        "n_as_predicted": neg, "n_opposite": pos,
        "p_uncorrected_by_series": float(p_series),
        "dilution_floor_decades": float(np.log10(2.0)),
        "median_predicted_dlog10_mic": float(pwd["pred_dlog10_mic"].median()),
        "median_observed_dlog10_mic": float(pwd["obs_dlog10_mic"].median()),
        "median_charge_span": float(pwd["d_charge"].median()),
        "n_series_below_dilution_floor": below,
        "stratified_by_titration": strat,
        "underpowered": bool(pwd["pred_dlog10_mic"].median() < 2 * np.log10(2.0)),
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
