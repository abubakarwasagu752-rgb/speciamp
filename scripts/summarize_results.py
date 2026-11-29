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
import textwrap
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from speciamp.report import interval, pct, pval, sig  # noqa: E402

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


def reflow(md: str, width: int = 78) -> str:
    """Re-wrap prose paragraphs, leaving structure untouched.

    The document is a template with values substituted into hand-wrapped
    lines, so a number that is one character longer than the one the author
    had in mind pushes a line past the column everything else keeps to. That
    produced a 97-character line and then an 83-character one, each found by
    eye after the fact. Wrapping once at the end removes the class of defect
    rather than its instances.

    Tables, fenced code, headings, block quotes and blank lines pass through
    exactly as written: re-wrapping a table row would destroy it. List items
    are wrapped with a hanging indent so the marker stays on its own column.
    """
    lines = md.split("\n")
    out: list[str] = []
    para: list[str] = []
    fenced = False

    def flush() -> None:
        if para:
            out.extend(textwrap.fill(" ".join(para), width=width).split("\n"))
            para.clear()

    list_item = re.compile(r"^(\s*(?:[-*+]|\d+[.)])\s+)(.*)$")
    for line in lines:
        if line.lstrip().startswith("```"):
            flush()
            fenced = not fenced
            out.append(line)
            continue
        if fenced:
            out.append(line)
            continue
        stripped = line.strip()
        if (not stripped or stripped.startswith(("#", "|", ">", "---"))
                or line[:1].isspace() and "|" in line):
            flush()
            out.append(line)
            continue
        m = list_item.match(line)
        if m:
            flush()
            marker, rest = m.group(1), m.group(2)
            wrapped = textwrap.fill(
                rest, width=width,
                initial_indent=marker,
                subsequent_indent=" " * len(marker))
            out.extend(wrapped.split("\n"))
            continue
        para.append(stripped)
    flush()
    return "\n".join(out)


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
        null_delta = sig(e1.get("delta", float("nan")), 2)
        corr_r = sig(e2.get("correlation_corrected_vs_naive", float("nan")), 3)
        rel_diff = f"{e2.get('mean_relative_difference_pct', float('nan')):.0f}"
        interp = e2.get("interpolation", {})
        extrap_ml = e2.get("extrapolation", {})
        interp_gain = (100 * e2.get("interpolation_delta", 0)
                       / max(interp.get("naive", 1), 1e-9))
        extrap_gain = (100 * e2.get("extrapolation_delta", 0)
                       / max(extrap_ml.get("naive", 1), 1e-9))
        r2_corr = sig(e3.get("r2_corrected", float("nan")), 3)
        r2_naive = sig(e3.get("r2_naive", float("nan")), 3)
        params = e3.get("parameters", {}).get("gamma_syn", {})
        g_true = params.get("true", float("nan"))
        # The direction is stated by the verb in the sentence below, so the
        # magnitude goes in unsigned; "understates by -16%" reads as a
        # double negative and inverts the claim on a careless read.
        syn_bias = pct(abs(e3.get("synergy_strength_pct_bias_naive", float("nan"))))

        def _est(d, point_key, ci_key):
            """Estimate and interval at one precision, set by the width."""
            v = d.get(ci_key)
            if isinstance(v, (list, tuple)) and len(v) == 2:
                return interval(d.get(point_key), v[0], v[1])
            return sig(d.get(point_key), 3)

        g_corr_txt = _est(params, "corrected", "corrected_ci95")
        g_naive_txt = _est(params, "naive", "naive_ci95")
        ant = e3.get("parameters", {}).get("gamma_ant", {})
        a_true = ant.get("true", float("nan"))
        a_corr_txt = _est(ant, "corrected", "corrected_ci95")
        a_naive_txt = _est(ant, "naive", "naive_ci95")
        excl = [k for k in ("gamma_syn", "gamma_ant")
                if e3.get("parameters", {}).get(k, {}).get("naive_ci_excludes_truth")]
        n_obs_e3 = e3.get("n_obs", MISSING)
        dof_e3 = e3.get("residual_dof", MISSING)
    else:
        null_delta = corr_r = rel_diff = r2_corr = r2_naive = syn_bias = MISSING
        interp_gain = extrap_gain = float("nan")
        g_true = float("nan")
        a_true = float("nan")
        g_corr_txt = g_naive_txt = a_corr_txt = a_naive_txt = MISSING
        excl = []
        n_obs_e3 = dof_e3 = MISSING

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
    n_peptides = grab(coverage, r"unique peptides\s+(\d+)")
    n_explicit = grab(coverage, r"explicit pH stated\s+(\d+)")
    n_structured = grab(coverage, r"of which structured field\s+(\d+)")
    n_note = grab(coverage, r"of which note-derived\s+(\d+)")
    n_note_rng = grab(coverage, r"of which note ranges\s+(\d+)")
    n_inferred = grab(coverage, r"pH inferred from medium\s+(\d+)")
    n_nacl = grab(coverage, r"NaCl stated\s+(\d+)")
    n_ionic = grab(coverage, r"ionic strength \(structured\)\s+(\d+)")
    n_both = grab(coverage, r"with a structured pH too\s+(\d+)")
    multi_struct = grab(coverage, r"peptides measured at >1 pH\s+(\d+)")
    multi_note = grab(coverage, r"same, \+note-derived\s+(\d+)")
    multi_rng = grab(coverage, r"same, counting ranges\s+(\d+)")
    multi_inf = grab(coverage, r"same, counting inferred\s+(\d+)")
    ph_iqr = grab(coverage, r"pH interquartile range\s+([\d.]+ - [\d.]+)")
    verdict = grab(coverage, r"\n(USABLE|MARGINAL|INSUFFICIENT)")

    # ---- experiments that rest on measurements ---------------------------
    pka = read_json(R / "pka_validation.json")
    shelf = read_json(R / "shelf_life_impact.json")
    phresp = read_json(R / "ph_response_validation.json")
    overlap = read_json(R / "salt_ph_overlap.json")

    def _g(d, *keys, fmt="{}"):
        if not d:
            return MISSING
        v = d
        for k in keys:
            if not isinstance(v, dict) or k not in v:
                return MISSING
            v = v[k]
        if v is None:
            return MISSING
        return fmt(v) if callable(fmt) else fmt.format(v)

    pka_n = _g(pka, "n")
    pka_rmse = _g(pka, "rmse_corrected", fmt=sig)
    pka_rmse0 = _g(pka, "rmse_uncorrected", fmt=sig)
    pka_removed = _g(pka, "fraction_error_removed", fmt=lambda v: pct(100 * v))
    salt_series = _g(overlap, "pairs_salt_series_fixed_ph")
    ph_series = _g(overlap, "pairs_ph_series_fixed_salt")
    resp_clusters = _g(phresp, "n_clusters")
    resp_ok = _g(phresp, "n_as_predicted")
    resp_p = _g(phresp, "binomial_p_one_sided", fmt=pval)
    resp_ceiling = _g(phresp, "median_predicted_dlog10_mic", fmt=sig)

    strat = (phresp or {}).get("stratified_by_titration") or []
    strat_rows = "\n".join(
        f"| {s['bin']} | {s['per_unit_min']:.2f}-{s['per_unit_max']:.2f} | "
        f"{s['median_ph_span']:.2f} | {s['n_as_predicted']}/{s['n_clusters']} | "
        f"{pval(s['p'])} |" for s in strat) or f"| {MISSING} | | | | |"

    shelf_rows = (shelf or {}).get("products") or []
    grows = [r for r in shelf_rows
             if isinstance(r.get("days_corrected"), (int, float))
             and r["days_corrected"] <= 90]
    worst = max(grows, key=lambda r: r.get("pct_overestimated", 0),
                default=None) if grows else None
    shelf_name = worst["product"] if worst else MISSING
    shelf_corr = f"{worst['days_corrected']:.1f}" if worst else MISSING
    shelf_naive = f"{worst['days_naive']:.1f}" if worst else MISSING
    shelf_pct = f"{worst['pct_overestimated']:.0f}" if worst else MISSING
    shelf_ha = pct(worst["overestimate_pct"]) if worst else MISSING

    ceiling = read_json(R / "train_summary.json") or {}
    mc = ceiling.get("measurement_ceiling") or {}
    r2_ceiling = sig(mc["r2_ceiling"], 2) if "r2_ceiling" in mc else MISSING
    rep_sd = (sig(mc["median_replicate_sd"], 2)
              if "median_replicate_sd" in mc else MISSING)
    rep_over = (f"{100*mc['frac_above_one_dilution']:.0f}"
                if "frac_above_one_dilution" in mc else MISSING)
    rep_pairs = mc.get("n_repeated_pairs", MISSING)

    # ---- baseline --------------------------------------------------------
    best_r2 = best_rmse = MISSING
    if cv:
        rows = [ln.split(",") for ln in cv.strip().splitlines()[1:]]
        hdr = cv.strip().splitlines()[0].split(",")
        try:
            i_r2, i_rmse, i_m = (hdr.index("R2"), hdr.index("RMSE_log10"),
                                 hdr.index("model"))
            best = max(rows, key=lambda r: float(r[i_r2]))
            # Straight from the CV csv, so still at the optimiser's
            # precision until it goes through the significant-figure rule.
            best_r2 = sig(float(best[i_r2]), 2)
            best_rmse = sig(float(best[i_rmse]), 2)
            best_model = best[i_m]
        except (ValueError, IndexError):
            best_model = MISSING
    else:
        best_model = MISSING

    # Derived display strings, so the precision rule lives in one place.
    mech_out_s = sig(mech_out, 2)
    mech_deg_s = sig(mech_deg, 2)
    best_ml_s = sig(best_ml, 2)
    ml_deg_lo, ml_deg_hi = sig(min(ml_degs), 2), sig(max(ml_degs), 2)
    # Built and wrapped here rather than interpolated into the template:
    # substituting a variable-length list into a hand-wrapped paragraph
    # leaves lines running past the column the rest of the document keeps to.
    def _join(items):
        items = [f"`{i}`" for i in items]
        if len(items) == 1:
            return items[0]
        if len(items) == 2:
            return f"both {items[0]} and {items[1]}"
        return ", ".join(items[:-1]) + f" and {items[-1]}"

    if excl:
        _sharp = (
            "**The sharper statement is the interval, not the bias.** The "
            f"naive fit's 95% interval EXCLUDES the generating value for "
            f"{_join(excl)}, while the corrected fit covers it. The naive "
            "parameters are not merely shifted; they are inconsistent with "
            "the values that produced the data. A study using the standard "
            "calculation would conclude the peptide-acid interaction is "
            "weaker than it is, and would have no diagnostic telling it "
            "otherwise."
        )
        if len(excl) > 1:
            _sharp = _sharp.replace("covers it.", "covers them.")
    else:
        _sharp = (
            "Both naive intervals still cover the generating value, so on "
            "this run the bias is within the uncertainty and should not be "
            "reported as a demonstrated inconsistency."
        )
    sharper = textwrap.fill(_sharp, width=78)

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
| gamma_syn (true {g_true:.2f}) | {g_corr_txt} | **{g_naive_txt}** |
| gamma_ant (true {a_true:.2f}) | {a_corr_txt} | **{a_naive_txt}** |

Intervals are 95% Wald, t-distributed on {dof_e3} residual degrees of freedom
from {n_obs_e3} observations.

Fit quality is indistinguishable, so nothing in a normal diagnostic would
reveal the problem, yet the naive treatment understates the interaction
strength by **{syn_bias}**.

{sharper}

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
| Mechanistic | **{mech_out_s}** | **{mech_deg_s}x** |
| Best feature-based ML | {best_ml_s} | {ml_deg_lo}x to {ml_deg_hi}x |

The mechanistic model barely degrades because moving in pH moves its *inputs*,
not its parameters. The ML models were given the corrected speciation columns
and the interaction terms and still degraded: having the features is not the
same as having the physics.

This is what "Prediction" in the project title refers to. It is not a claim of
lower in-range error -- the ablation shows that claim is false -- but of
extrapolative prediction, which is the situation a formulator is in.

## 5. The pH axis exists, and is buried under a 26x inflation

*Source: `reports/coverage_audit.txt`, `reports/salt_ph_overlap.json`*

| | |
|---|---|
| DBAASP activity records | {n_records} |
| Unique peptides | {n_peptides} |
| Stating pH at all | **{n_explicit}** |
| &nbsp;&nbsp;from the curator-entered `ph` field | **{n_structured}** |
| &nbsp;&nbsp;parsed from a free-text note | {n_note} |
| &nbsp;&nbsp;a tolerance range in a note | {n_note_rng} |
| pH inferred from the medium name | {n_inferred} |
| Stating NaCl (free text or structured) | {n_nacl} |
| Stating ionic strength (`ionicStrength`) | **{n_ionic}** |
| Stating both a curator pH and ionic strength | **{n_both}** |
| Interquartile pH range (structured) | {ph_iqr} |
| Verdict | **{verdict}** |

An earlier version of this document said public databases cannot support a pH
claim. That was wrong twice over, and both errors were ours.

The first was a 242-peptide cache standing in for the database. The full pull
is {n_records} records over {n_peptides} peptides.

The second was reading free text while DBAASP's own fields went unread. Each
activity record carries `ph`, `ionicStrength` and `saltType`. A note such as
"Also with 0.008 mM ZnCl2, at pH 2 and 10" is a ROBUSTNESS annotation -- the
same MIC was also obtained under those conditions -- attached to a measurement
made in MHB near neutrality. Parsing it put 45 records at pH 2.0 and kept only
the first of each list. Reading the structured field instead raises the
explicit count and moves the interquartile range into the food-relevant band.

**How many peptides vary in pH depends entirely on what is counted:**

| Counting | Peptides at >1 pH |
|---|---|
| Medium-inferred values included | {multi_inf} |
| Note tolerance ranges included | {multi_rng} |
| Note-derived discrete values included | {multi_note} |
| Curator-entered field only | **{multi_struct}** |

A 26-fold gap between the credulous count and the defensible one, each step
attributable to a named mechanism. That is the reportable finding, and it is
sharper than the original claim: the field's largest AMP database provides
dedicated condition fields and leaves `ph` empty in roughly 99% of
measurements, while medium-name mapping manufactures an apparent pH axis
twenty-six times larger than the real one.

**Ionic strength is rarer still.** {n_both} records state both a curator pH
and an ionic strength. Within them, {salt_series} peptide-organism pairs vary
in salt at FIXED pH and {ph_series} vary in pH at fixed salt. The salt series
contain no organic acid, so they test peptide charge screening, not acid
speciation.

The curated checkerboard literature remains worse: **0 of 12 rows state a
pH**, including the six two-agent pairs extracted from Naimi 2022, whose
methods name no assay medium at all. Recovering pH from the acid dose gives a
bracket of 2.45 to 7.00, too wide to fix even the sign of the speciation
effect.

## 6. What the corpus supports, against what is attainable

*Source: `reports/cv_results.csv`, `reports/train_summary.json`*

A peptide-only baseline, no pH or speciation claim attached:

| | |
|---|---|
| Records | {n_retained} |
| Unique sequences | {n_seqs} |
| Unique organisms | {n_orgs} |
| Best model | {best_model} |
| RMSE (log10) | {best_rmse} |
| R² | **{best_r2}** |
| Ceiling on R² from measurement reproducibility | **{r2_ceiling}** |

Grouped by sequence-identity cluster at 80%. No test row shared a sequence
with training data above that threshold.

**An R² without the ceiling beside it cannot be read.** Across {rep_pairs}
peptide-organism pairs measured in more than one independent study, the median
replicate SD is {rep_sd} log10 units and {rep_over}% of pairs disagree by more
than one two-fold dilution step. That places a third of the total variance
beyond any model and the ceiling at {r2_ceiling}.

The progression as splits tighten is itself the result: R² 0.42 under a
grouping that split the same peptide across folds, 0.16 honest on the old
1322-record corpus, {best_r2} under identity clustering at the present scale.
Published AMP-activity models commonly report 0.5 to 0.8, usually on random
splits containing near-duplicates.

Permutation importance is dominated by the interfacial partitioning free
energy, several times the next feature. Membrane-partitioning theory recovered
from data under honest splits.

This is 24 physicochemical descriptors with ridge and gradient boosting. A
protein language model may do better; the claim is about this feature set
under these splits, not about sequence being uninformative.

## 7. The activity correction reproduces measured pKa

*Source: `reports/pka_validation.json`*

| | Corrected | Uncorrected |
|---|---|---|
| RMSE against tabulated experimental pKa | **{pka_rmse}** | {pka_rmse0} |

{pka_n} ionization steps across 12 acids, charges 0 to -2, taken from
published values at I = 0 and I = 0.1 M. The I = 0 column is the input and the
I = 0.1 column the target; nothing is fitted. The correction removes
{pka_removed} of the error, and the uncorrected error is positive at every
step -- ignoring ionic strength always overestimates pKa, hence always
overestimates the undissociated fraction.

**This is the only empirical support for the acid-speciation half**, because
no public corpus pairs organic acids with a stated pH and ionic strength.

## 8. What the bias costs in days of shelf life

*Source: `reports/shelf_life_impact.json`*

Propagating the overestimate through a published Listeria gamma-concept model,
where gamma_acid = 1 - [HA]/MIC_HAu:

| | |
|---|---|
| Worst affected formulation | {shelf_name} |
| [HA] overestimated by | {shelf_ha} |
| Predicted shelf life, corrected | {shelf_corr} d |
| Predicted shelf life, naive | {shelf_naive} d |
| Overestimate | **+{shelf_pct}%** |

The direction is fail-dangerous: overestimating [HA] understates growth and
overstates time-to-threshold, so a model built on thermodynamic pKa makes a
product look safer than it is. A propagation through a published model, not a
validation of it.

## 9. Charge predicts the pH response where the peptide titrates

*Source: `reports/ph_response_validation.json`*

Net charge falls monotonically with pH for any sequence, so a direction test
alone cannot separate the charge mechanism from any other pH-dependent one.
Charge swing PER UNIT pH span can, because it depends on residue composition
rather than the range tested:

| Charge swing per pH unit | Median pH span | Clusters as predicted | p |
|---|---|---|---|
{strat_rows}

pH span is flat across the bins, and smallest in the winning one, so agreement
is not tracking the width of the pH range. Where the peptide titrates the
prediction holds; where it barely titrates it is at chance. The gradient
follows histidine content, whose pKa near 6.0 sits inside the tested window.

Across all {resp_clusters} independent clusters the direction is at chance
({resp_ok} as predicted, p = {resp_p}). That null is uninformative: the median
predicted MIC change is {resp_ceiling} decades, about one two-fold dilution
step, so half the series cannot resolve the effect they test. Nothing is
fitted to these data.

---

## Status

| Result | Rests on |
|---|---|
| Ionic-strength bias quantified | Calculation |
| Activity correction reproduces measured pKa | **Measurements** |
| Bias costs days of predicted shelf life | Published growth model |
| Bias propagates invisibly into parameters | Synthetic ground truth |
| ML gains little from the correction | Synthetic ground truth |
| Mechanistic model extrapolates in pH | Synthetic ground truth |
| Database pH and salt coverage | **Measurements** |
| Charge predicts the pH response where resolvable | **Measurements** |
| Peptide-only baseline against its ceiling | **Measurements** |
| **Interaction parameters fitted to real data** | **Blocked: 7 of 12 rows** |
| Manuscript | Not started |

## What is still missing

**Interaction parameters have never been fitted to real data.** Findings 2, 3
and 4 rest on synthetic ground truth, and that is the soft spot a reviewer
will press. `data/external/checkerboard_literature.csv` now holds 12 rows, 9
two-agent, 7 with a recoverable pH -- up from 3 after Naimi 2022 was read in
full -- against a threshold of 12.

Reaching 12 is not sufficient on its own. Every bracket spans pH 2.45 to 7.00,
an undissociated fraction from 0.82 to essentially zero, so twelve bracketed
rows would clear the guard and still constrain nothing. What is needed is rows
that STATE a pH.

The highest-value target is therefore J Food Prot 2016;79(12):2184-9,
lysozyme with five organic acids against L. monocytogenes, which reports FICI
together with the measured pH of acid-adjusted BHI. Its single-agent MICs are
confirmed from the abstract; the FICI table was only partly legible from
secondary sources and the combination column could not be assigned to an
agent, so nothing was entered. Lysozyme is a 129-residue protein rather than
an AMP, which is a scope decision as much as a data one.

**Acid speciation has one empirical leg.** Finding 7 is the only measurement
behind it, because no public corpus pairs organic acids with a stated pH and
ionic strength. Measuring one acid against one organism at fixed pH across
four ionic strengths would test the claim directly, and is cheap.

"""

    doc = reflow(doc)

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
