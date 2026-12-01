#!/usr/bin/env python3
"""Generate every manuscript figure in PNG, SVG, PDF and TIFF.

Each figure is drawn from a file in reports/ and names that file, so no
number here is typed by hand. A figure whose input has not been produced is
SKIPPED with a line saying which file is missing, rather than drawn from
plausible-looking values: a figure is evidence, and one assembled from
remembered numbers is not.

Main text, in the order the argument runs:

  fig1  the speciation bias            bias_map.csv, pka_shift_by_step.csv
  fig2  validation against measured pKa   pka_validation.json
  fig3  the bias is invisible to fit   activity_correction_experiment.json
  fig4  what it costs in shelf life    shelf_life_impact.json

Supplementary:

  figS1  pH coverage in DBAASP         coverage_audit.json / .txt
  figS2  model against the measurement ceiling   train_summary.json
  figS3  what the correction buys for ML   activity_correction_experiment.json

Style, resolution and column widths follow Elsevier's artwork instructions;
see speciamp.viz.elsevier. Gridlines are off in every figure.

Usage
-----
    python scripts/make_figures.py
    python scripts/make_figures.py --only fig2 fig4
    python scripts/make_figures.py --formats png pdf --outdir figures
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from speciamp.report import pct, sig  # noqa: E402
from speciamp.speciation.activity import (  # noqa: E402
    DAVIES_VALID_MAX_I,
    conditional_pka,
    davies_peak_ionic_strength,
)
from speciamp.viz import elsevier as E  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger("figures")

# matplotlib's PDF writer logs every subsetted font table at INFO, which
# buries the one line per figure that the user actually needs to read.
logging.getLogger("fontTools").setLevel(logging.WARNING)
logging.getLogger("fontTools.subset").setLevel(logging.WARNING)
logging.getLogger("matplotlib.font_manager").setLevel(logging.WARNING)

R = REPO_ROOT / "reports"


def species_label(z: int) -> str:
    """Chemical charge notation, not an exponent.

    A charge of -2 is written HA^{2-}, with the magnitude before the sign.
    Formatting it as HA^{-2} reads as "HA to the power minus two", which is
    what the first version of these figures did on every axis it appeared.
    """
    z = int(z)
    if z == 0:
        return "HA"
    sign = "-" if z < 0 else "+"
    mag = abs(z)
    return f"HA$^{{{sign}}}$" if mag == 1 else f"HA$^{{{mag}{sign}}}$"


class Missing(Exception):
    """An input this figure needs has not been produced."""


def read_json(name: str) -> dict:
    path = R / name
    if not path.is_file():
        raise Missing(f"reports/{name}")
    return json.loads(path.read_text())


def read_csv(name: str) -> pd.DataFrame:
    path = R / name
    if not path.is_file():
        raise Missing(f"reports/{name}")
    return pd.read_csv(path)


# ---------------------------------------------------------------------------
# Titles and captions
# ---------------------------------------------------------------------------

# A short title, drawn on the figure, and the caption that belongs in the
# manuscript. Elsevier sets captions as text below the artwork and asks that
# the artwork itself carry no title, so --no-titles produces the files to
# submit while the default produces the ones that are easier to talk about
# in a draft. The captions file is written either way.
TITLES = {
    "fig1": "Ionic strength biases calculated acid speciation",
    "fig2": "The activity correction reproduces measured $\\mathrm{p}K_"
            "\\mathrm{a}$",
    "fig3": "The speciation bias is invisible to goodness-of-fit",
    "fig4": "What the bias costs depends on which MIC convention is used",
    "figS1": "pH coverage in DBAASP depends on what is counted",
    "figS2": "Model performance against the measurement ceiling",
    "figS3": "What the correction buys a predictive model",
}

NUMBERS = {"fig1": "Fig. 1", "fig2": "Fig. 2", "fig3": "Fig. 3",
           "fig4": "Fig. 4", "figS1": "Fig. S1", "figS2": "Fig. S2",
           "figS3": "Fig. S3"}

CAPTIONS = {
    "fig1": (
        "Ionic strength biases calculated acid speciation. (a) Percentage "
        "by which the Henderson-Hasselbalch calculation overestimates "
        "undissociated acid, for a representative monoprotic preservative, "
        "across pH and ionic strength. Cells outside the inhibitory window "
        "are masked: a relative error grows without bound as the "
        "undissociated fraction approaches zero, so values there are "
        "arithmetic artefacts. The dashed box marks the food-relevant band. "
        "(b) Shift from the thermodynamic to the conditional "
        "p$K_\\mathrm{a}$ for each ionization step. Under the Davies model "
        "the shift depends on the charge of the ionizing species and the "
        "ionic strength alone and not on the identity of the acid, so one "
        "curve stands for every acid at that charge. The dotted line marks "
        "the interior maximum, above which the predicted shift decreases; "
        "the shaded region lies beyond the range in which the Davies "
        "equation is usually considered valid."),
    "fig2": (
        "The activity correction reproduces measured p$K_\\mathrm{a}$. "
        "(a) Calculated against tabulated experimental values, with and "
        "without the activity correction; the dashed line is the identity. "
        "(b) Absolute error after correction, grouped by the charge of the "
        "protonated species, with the group mean marked. The ordering is "
        "predicted independently by the correction itself, which makes this "
        "a test of the model rather than a fit to it."),
    "fig3": (
        "The speciation bias is invisible to goodness-of-fit. (a) "
        "Parameters recovered from the same synthetic data under each "
        "treatment, each divided by the value that generated the data, with "
        "95% confidence intervals. The corrected fit covers the truth; the "
        "naive fit does not. (b) Coefficient of determination for the two "
        "fits, which are indistinguishable. No diagnostic available to a "
        "reader of the fit would reveal the difference in panel (a)."),
    "fig4": (
        "What the bias costs depends on which MIC convention is used. "
        "Predicted time to a defined log increase under each speciation "
        "treatment, for the products in which growth is predicted within "
        "the modelled period. Both panels share the same naive baseline "
        "(red). (a) The corrected undissociated acid is paired with a "
        "published MIC of undissociated acid, which was itself obtained "
        "from uncorrected speciation, so the two sides use different "
        "conventions. (b) Each undissociated acid is paired with the MIC of "
        "its own convention. Inhibition enters through the ratio of the "
        "two, so a factor common to both largely cancels and the "
        "differences collapse; what remains in (b) is the matrix-transfer "
        "residual of Section 3.4, not the raw bias. The growth model is "
        "unchanged throughout. Products for which no finite comparison "
        "exists are listed on the panel, including a fermented sausage "
        "predicted stable under every treatment but one, the exception "
        "being the mixed convention of panel (a)."),
    "figS1": (
        "pH coverage in DBAASP depends on what is counted. Peptides "
        "measured at more than one pH, counted four ways, each admitting "
        "one further source of inferred pH. Only the rightmost bar rests on "
        "a value entered by a curator. Note the logarithmic axis."),
    "figS2": (
        "Model performance against the measurement ceiling. The best "
        "cross-validated model, grouped by sequence-identity cluster, "
        "against the ceiling implied by the reproducibility of the "
        "measurements themselves. An R-squared cannot be interpreted "
        "without the ceiling beside it."),
    "figS3": (
        "What the correction buys a predictive model. Prediction error with "
        "naive and corrected speciation features, within the sampled range "
        "and when extrapolating in ionic strength. The gain is negligible "
        "within range and modest outside it, which is reported as a "
        "negative result rather than omitted."),
}


# ---------------------------------------------------------------------------
# Figure 1: the bias, and what sets its size
# ---------------------------------------------------------------------------

def fig1() -> tuple:
    """Overestimate of undissociated acid, and the pKa shift behind it.

    Panel (a) is an image, so the whole figure is COMBINATION artwork at
    500 dpi, not line art at 1000.
    """
    grid = read_csv("bias_map.csv")
    shift = read_csv("pka_shift_by_step.csv")

    fig = E.figure("double", height_mm=78)
    axes = fig.subplots(1, 2, width_ratios=[1.15, 1.0])
    ax_a, ax_b = axes
    E.no_gridlines(*axes)

    # (a) A representative monoprotic preservative. Acetic is chosen because
    # it is the acid a food reader knows best, not because it is extreme;
    # the figure caption says so and panel (b) shows the charge dependence
    # that makes the choice immaterial.
    acid = "acetic" if "acetic" in set(grid["acid"]) else sorted(
        grid["acid"].unique())[0]
    sub = grid[grid["acid"] == acid].copy()
    # Mask everything outside the inhibitory window. A relative error is
    # unbounded as the undissociated fraction goes to zero, so at high pH
    # this surface climbs without limit while the absolute difference is
    # nil. reports/bias_summary.txt excludes those points from every figure
    # it quotes; drawing them here would contradict the text and would put
    # the brightest part of the image in the region that means least.
    mM = sub["undissoc_corrected_M"] * 1000.0
    sub.loc[(mM < 0.5) | (mM > 50.0), "overestimate_pct"] = np.nan
    piv = sub.pivot_table(index="ionic_strength_M", columns="pH",
                          values="overestimate_pct", aggfunc="mean",
                          dropna=False)
    cmap = matplotlib.colormaps["viridis"].with_extremes(bad="0.92")
    im = ax_a.pcolormesh(piv.columns.values, piv.index.values,
                         np.ma.masked_invalid(piv.values),
                         cmap=cmap, shading="nearest", rasterized=True)
    cb = fig.colorbar(im, ax=ax_a, pad=0.02, fraction=0.055)
    cb.set_label("[HA] overestimated by (%)", fontsize=6.5)
    cb.outline.set_linewidth(0.4)
    cb.ax.tick_params(labelsize=6, width=0.4, length=2)

    # The food-relevant band, so the reader can see the figures quoted in
    # the text are read from inside it and not from the extremes.
    ax_a.add_patch(matplotlib.patches.Rectangle(
        (4.0, 0.1), 2.5, 0.3, fill=False, edgecolor="white",
        linewidth=0.8, linestyle=(0, (3, 1.5))))
    ax_a.text(5.25, 0.42, "food band", color="white", fontsize=6,
              ha="center", va="bottom")
    ax_a.text(0.985, 0.03, "grey: outside the\ninhibitory window",
              transform=ax_a.transAxes, fontsize=5.5, ha="right",
              va="bottom", color="0.25")
    ax_a.set_xlabel("pH")
    ax_a.set_ylabel("Ionic strength (mol L$^{-1}$)")
    E.panel_label(ax_a, "(a)")

    # (b) The shift by ionization step, computed over a dense range rather
    # than at the three ionic strengths the report tabulates, because the
    # feature worth seeing is the turn: the Davies term has an interior
    # maximum, so the shift stops growing and then shrinks. Three points
    # would draw a line that appears to flatten and say nothing about why.
    # One curve per charge, not per acid: under Davies the acid identity
    # does not enter, which is the claim panel (b) is making.
    ionic = np.linspace(0.005, 0.80, 400)
    pka_ref = 4.756
    charges = sorted(shift["z_protonated"].unique(), reverse=True)
    for i, z in enumerate(charges):
        curve = np.array([conditional_pka(pka_ref, int(z), float(v))
                          for v in ionic]) - pka_ref
        ax_b.plot(ionic, curve,
                  color=list(E.COLORS.values())[1 + i],
                  dashes=E.DASHES[i % len(E.DASHES)],
                  label=f"step {i + 1} ({species_label(z)})")

    peak = davies_peak_ionic_strength()
    ax_b.axvline(peak, color=E.COLORS["black"], linewidth=0.5,
                 dashes=(1, 1.2))
    # Above and left of the line: the curves all run below the zero axis,
    # so that corner is the only reliably empty part of the panel. The
    # first placement put this label on top of the step-3 curve.
    ax_b.annotate(f"maximum at\nI = {sig(peak, 3)} M", xy=(peak, 0.90),
                  xycoords=("data", "axes fraction"),
                  xytext=(-3, 0), textcoords="offset points",
                  fontsize=5.5, ha="right", va="top")
    ax_b.axvspan(DAVIES_VALID_MAX_I, ionic.max(), color="0.88",
                 linewidth=0, zorder=0)
    ax_b.text(DAVIES_VALID_MAX_I + 0.012, 0.62,
              "beyond the\nDavies range",
              transform=ax_b.get_xaxis_transform(),
              fontsize=5.5, va="top", ha="left", color="0.35")

    ax_b.axhline(0.0, color=E.COLORS["grey"], linewidth=0.4)
    ax_b.set_xlim(0, ionic.max())
    ax_b.set_xlabel("Ionic strength (mol L$^{-1}$)")
    ax_b.set_ylabel(r"$\mathrm{p}K_\mathrm{a}' - \mathrm{p}K_\mathrm{a}$")
    ax_b.legend(loc="lower left", fontsize=6)
    E.panel_label(ax_b, "(b)")

    return fig, "combination", f"representative acid: {acid}"


# ---------------------------------------------------------------------------
# Figure 2: validation against measured pKa
# ---------------------------------------------------------------------------

def fig2() -> tuple:
    """The only fully empirical leg of the central claim."""
    d = read_json("pka_validation.json")
    rows = pd.DataFrame(d["rows"])

    fig = E.figure("onehalf", height_mm=72)
    axes = fig.subplots(1, 2)
    ax_a, ax_b = axes
    E.no_gridlines(*axes)

    # (a) Predicted against measured, both treatments on one pair of axes so
    # the comparison is a distance from the same diagonal.
    lo = float(min(rows[["pka_meas", "pka_pred", "pka_I0"]].min())) - 0.4
    hi = float(max(rows[["pka_meas", "pka_pred", "pka_I0"]].max())) + 0.4
    ax_a.plot([lo, hi], [lo, hi], color=E.COLORS["grey"], linewidth=0.5,
              dashes=(3, 1.5), zorder=1)
    ax_a.scatter(rows["pka_meas"], rows["pka_I0"], s=9,
                 facecolor="none", edgecolor=E.COLORS["red"],
                 linewidth=0.6, marker="s", zorder=2,
                 label=f"uncorrected (RMSE {sig(d['rmse_uncorrected'])})")
    ax_a.scatter(rows["pka_meas"], rows["pka_pred"], s=9,
                 facecolor=E.COLORS["blue"], edgecolor="none",
                 marker="o", zorder=3,
                 label=f"corrected (RMSE {sig(d['rmse_corrected'])})")
    ax_a.set_xlim(lo, hi)
    ax_a.set_ylim(lo, hi)
    ax_a.set_aspect("equal", adjustable="box")
    ax_a.set_xlabel(r"Measured p$K_\mathrm{a}$")
    ax_a.set_ylabel(r"Calculated p$K_\mathrm{a}$")
    ax_a.legend(loc="upper left", fontsize=6)
    E.panel_label(ax_a, "(a)")

    # (b) Error by charge of the ionizing species. This is the ordering the
    # correction predicts independently, so it is the panel that makes the
    # validation a test rather than a curve fit.
    groups = sorted(rows["z_protonated"].unique(), reverse=True)
    positions = np.arange(len(groups))
    for i, z in enumerate(groups):
        err = rows.loc[rows["z_protonated"] == z, "err"].abs().values
        jitter = (np.random.default_rng(i).uniform(-0.09, 0.09, len(err))
                  if len(err) > 1 else np.zeros(len(err)))
        ax_b.scatter(positions[i] + jitter, err, s=8,
                     facecolor=E.COLORS["blue"], edgecolor="none", alpha=0.85)
        ax_b.hlines(float(np.mean(err)), positions[i] - 0.22,
                    positions[i] + 0.22, color=E.COLORS["black"],
                    linewidth=0.9)
    # n per group, because the HA(2-) mean rests on two measurements and a
    # bar drawn at the same weight as one resting on twelve would overstate
    # it. The ordering is the finding; the counts say how firmly it is held.
    for i, z in enumerate(groups):
        n = int((rows["z_protonated"] == z).sum())
        ax_b.annotate(f"n = {n}", (positions[i], 0.0),
                      xycoords=("data", "axes fraction"),
                      xytext=(0, -2), textcoords="offset points",
                      ha="center", va="top", fontsize=5.5, color="0.3")
    ax_b.set_xticks(positions)
    ax_b.set_xticklabels([species_label(z) for z in groups])
    ax_b.tick_params(axis="x", pad=9)
    ax_b.set_xlabel("Protonated species")
    ax_b.set_ylabel(r"$|$error$|$ after correction (p$K_\mathrm{a}$ units)")
    ax_b.set_xlim(-0.5, len(groups) - 0.5)
    ax_b.set_ylim(bottom=0)
    E.panel_label(ax_b, "(b)")

    note = (f"n = {d['n']} ionization steps, "
            f"{pct(100 * d['fraction_error_removed'])} of error removed")
    return fig, "line", note


# ---------------------------------------------------------------------------
# Figure 3: the bias is invisible to goodness-of-fit
# ---------------------------------------------------------------------------

def fig3() -> tuple:
    d = read_json("activity_correction_experiment.json")
    e3 = d.get("E3_mechanistic") or {}
    params = e3.get("parameters") or {}
    if not params:
        raise Missing("E3_mechanistic.parameters in "
                      "activity_correction_experiment.json")

    fig = E.figure("onehalf", height_mm=68)
    axes = fig.subplots(1, 2, width_ratios=[1.35, 1.0])
    ax_a, ax_b = axes
    E.no_gridlines(*axes)

    # (a) Each parameter on its own axis, normalised by the true value, so
    # two parameters of different magnitude can be read on one panel and the
    # question "does the interval cover the truth" is a single vertical line.
    names = [n for n in ("gamma_syn", "gamma_ant") if n in params]
    labels = {"gamma_syn": r"$\gamma_\mathrm{syn}$",
              "gamma_ant": r"$\gamma_\mathrm{ant}$"}
    offsets = {"corrected": 0.16, "naive": -0.16}
    styles = {"corrected": (E.COLORS["blue"], "o"),
              "naive": (E.COLORS["red"], "s")}

    for i, name in enumerate(names):
        p = params[name]
        truth = float(p["true"])
        for which in ("corrected", "naive"):
            value = float(p[which]) / truth
            ci = p.get(f"{which}_ci95")
            colour, marker = styles[which]
            # Inverted so the first parameter in `names` sits at the top,
            # matching the order the text discusses them in.
            y = (len(names) - 1 - i) + offsets[which]
            if ci:
                ax_a.plot([ci[0] / truth, ci[1] / truth], [y, y],
                          color=colour, linewidth=0.9, solid_capstyle="butt")
                for end in ci:
                    ax_a.plot([end / truth] * 2, [y - 0.05, y + 0.05],
                              color=colour, linewidth=0.9)
            ax_a.plot([value], [y], marker=marker, color=colour,
                      markersize=3.2, linestyle="none",
                      label=which if i == 0 else None)
    ax_a.axvline(1.0, color=E.COLORS["black"], linewidth=0.6,
                 dashes=(3, 1.5))
    # Inside the axes: at len(names) - 0.42 this sat above the top limit
    # and was clipped out of the panel entirely.
    ax_a.text(1.0, 0.985, " true value", transform=ax_a.get_xaxis_transform(),
              fontsize=6, va="top", ha="left")
    ax_a.set_yticks(range(len(names)))
    ax_a.set_yticklabels([labels.get(n, n) for n in reversed(names)])
    ax_a.set_ylim(-0.5, len(names) - 0.5)
    ax_a.set_xlabel("Fitted value / true value")
    ax_a.legend(loc="lower right", fontsize=6)
    E.panel_label(ax_a, "(a)")

    # (b) The diagnostic that fails to notice. Two bars that a reader cannot
    # tell apart is the point, so the axis starts at zero and the values are
    # printed: an inset-scaled version would manufacture a visible gap.
    r2 = [e3.get("r2_corrected"), e3.get("r2_naive")]
    bars = ax_b.bar([0, 1], r2, width=0.55,
                    color=[E.COLORS["blue"], E.COLORS["red"]],
                    edgecolor="none")
    for rect, value in zip(bars, r2, strict=True):
        ax_b.text(rect.get_x() + rect.get_width() / 2,
                  float(value) + 0.02, sig(value, 3),
                  ha="center", va="bottom", fontsize=6.5)
    ax_b.set_xticks([0, 1])
    ax_b.set_xticklabels(["corrected", "naive"])
    ax_b.set_ylim(0, 1.12)
    ax_b.set_ylabel(r"$R^2$ of the fit")
    E.panel_label(ax_b, "(b)")

    excl = [n for n in names
            if params[n].get("naive_ci_excludes_truth")]
    note = (f"naive 95% CI excludes the truth for {len(excl)} of "
            f"{len(names)} parameters; n = {e3.get('n_obs')}, "
            f"dof = {e3.get('residual_dof')}")
    return fig, "line", note


# ---------------------------------------------------------------------------
# Figure 4: what the bias costs in shelf life
# ---------------------------------------------------------------------------

def fig4(cutoff_days: float = 90.0) -> tuple:
    """What the bias costs, under each of the two MIC conventions.

    Published MIC_u values were themselves obtained from uncorrected
    speciation, so pairing a corrected [HA] with a published MIC_u mixes
    conventions (panel a), while pairing each [HA] with the MIC_u of its own
    convention does not (panel b). Inhibition enters through [HA]/MIC_u, so
    a factor common to both largely cancels, and the gap in panel b is the
    matrix-transfer residual rather than the raw bias. Showing only panel a
    would present an artefact as the result.

    Products with no finite comparison are reported as text beside the
    panel rather than plotted: a 6000-day value sets the scale and collapses
    every real result onto the origin, which is what the first version of
    this figure did. The disagreement is a result in its own right, so they
    are not dropped.
    """
    d = read_json("shelf_life_impact.json")
    prods = pd.DataFrame(d["products"])
    cols = ("days_corrected", "days_naive", "days_corrected_consistent",
            "pct_overestimated", "pct_overestimated_consistent")
    for col in cols:
        # to_numeric turns the JSON "Infinity" into float inf, and notna()
        # considers inf present, so a finiteness test must be explicit.
        prods[col] = pd.to_numeric(prods[col], errors="coerce").replace(
            [np.inf, -np.inf], np.nan)

    k_log = float((d.get("config") or {}).get("log_increase", 1.0))
    k_txt = f"{k_log:g}-log"

    panels = [("a", "days_corrected", "pct_overestimated",
               "mixed: corrected [HA], published MIC"),
              ("b", "days_corrected_consistent",
               "pct_overestimated_consistent",
               "consistent: each [HA] with its own MIC")]

    finite = (np.isfinite(prods["days_naive"])
              & np.isfinite(prods["days_corrected"])
              & np.isfinite(prods["days_corrected_consistent"]))
    within = finite & (prods[[c for _, c, _, _ in panels]
                             + ["days_naive"]].max(axis=1) <= cutoff_days)
    plotted = prods[within].sort_values("pct_overestimated")
    if plotted.empty:
        raise Missing(f"no product spoiling within {cutoff_days:.0f} days "
                      "in shelf_life_impact.json")

    excluded = []
    for _, row in prods[~within].iterrows():
        dn, dc, dk = (row["days_naive"], row["days_corrected"],
                      row["days_corrected_consistent"])
        if pd.isna(dn) and pd.isna(dc) and pd.isna(dk):
            why = "no growth predicted under any treatment"
        elif pd.isna(dn) and pd.isna(dk) and not pd.isna(dc):
            why = (f"no growth except under the mixed convention, where it "
                   f"is {sig(dc, 2)} days")
        elif pd.isna(dn):
            why = "no growth under the naive calculation"
        else:
            why = f"beyond {cutoff_days:.0f} days"
        excluded.append((str(row["product"]), why))

    height = 30.0 + 2 * (8.0 * len(plotted)) + 4.0 * len(excluded)
    fig = E.figure("onehalf", height_mm=max(78.0, height))
    axes = fig.subplots(2, 1, sharex=True)

    xmax = float(np.nanmax(plotted[["days_naive", "days_corrected",
                                    "days_corrected_consistent"]].values))
    y = np.arange(len(plotted))
    for ax, (label, day_col, pct_col, blurb) in zip(axes, panels,
                                                    strict=True):
        E.no_gridlines(ax)
        for yi, (_, row) in zip(y, plotted.iterrows(), strict=True):
            ax.plot([row[day_col], row["days_naive"]], [yi, yi],
                    color=E.COLORS["grey"], linewidth=0.8, zorder=1,
                    solid_capstyle="butt")
        ax.scatter(plotted[day_col], y, s=11, zorder=3,
                   color=E.COLORS["blue"], marker="o",
                   label="activity-corrected")
        ax.scatter(plotted["days_naive"], y, s=11, zorder=3,
                   color=E.COLORS["red"], marker="s",
                   label="naive Henderson-Hasselbalch")
        for yi, (_, row) in zip(y, plotted.iterrows(), strict=True):
            value = row[pct_col]
            if np.isfinite(value):
                ax.annotate(
                    f"{'+' if value >= 0 else ''}{pct(value)}",
                    (max(row["days_naive"], row[day_col]), yi),
                    textcoords="offset points", xytext=(4, 0),
                    fontsize=6, va="center")
        ax.set_yticks(y)
        ax.set_yticklabels([str(p) for p in plotted["product"]])
        ax.set_ylim(-0.6, len(plotted) - 0.4)
        ax.set_xlim(0, xmax * 1.28)
        E.panel_label(ax, label)
        ax.text(0.99, 0.04, blurb, transform=ax.transAxes, fontsize=5.5,
                ha="right", va="bottom", color="0.25")

    axes[0].legend(loc="lower right", fontsize=6,
                   bbox_to_anchor=(1.0, 0.16))
    axes[-1].set_xlabel(f"Predicted time to a {k_txt} increase (days)")

    if excluded:
        lines = ["Not shown (no finite comparison):"]
        lines += [f"  {name} \u2014 {why}" for name, why in excluded]
        axes[0].text(0.0, 1.02, "\n".join(lines),
                     transform=axes[0].transAxes, fontsize=5.5, va="bottom",
                     ha="left", color="0.25")

    note = (f"{len(plotted)} of {len(prods)} products reach a {k_txt} "
            f"increase within {cutoff_days:.0f} days under every treatment; "
            f"{len(excluded)} reported as text")
    return fig, "line", note


# ---------------------------------------------------------------------------
# Supplementary figures
# ---------------------------------------------------------------------------

def figS1() -> tuple:
    """How many peptides vary in pH depends entirely on what is counted.

    The chain is read from the audit's own output rather than retyped. Each
    step names the mechanism that inflates the count, which is the point of
    the figure: the gap between the credulous and the defensible count is
    not noise, it is four identifiable decisions.
    """
    path = REPO_ROOT / "data" / "interim" / "coverage_report.json"
    if not path.is_file():
        raise Missing("data/interim/coverage_report.json (run "
                      "scripts/audit_data.py)")
    d = json.loads(path.read_text())

    # Ordered widest to narrowest; each label says what is being admitted.
    steps = [
        ("medium-inferred\nvalues included",
         "n_peptides_with_multiple_ph_incl_inferred"),
        ("note tolerance\nranges included", "n_peptides_with_multiple_ph"),
        ("note-derived discrete\nvalues included",
         "n_peptides_with_multiple_ph_discrete"),
        ("curator-entered\nfield only",
         "n_peptides_with_multiple_ph_structured"),
    ]
    present = [(lbl, d[key]) for lbl, key in steps
               if isinstance(d.get(key), (int, float)) and d[key]]
    if len(present) < 2:
        raise Missing("fewer than two populated counts in "
                      "data/interim/coverage_report.json")

    labels = [lbl for lbl, _ in present]
    values = [float(v) for _, v in present]

    fig = E.figure("onehalf", height_mm=66)
    ax = fig.subplots()
    E.no_gridlines(ax)
    x = np.arange(len(values))
    # Narrowing colour as the count narrows, so the direction reads even in
    # greyscale; the log axis is necessary because the ends differ 26-fold.
    ax.bar(x, values, width=0.6, color=E.COLORS["blue"], edgecolor="none")
    for xi, v in zip(x, values, strict=True):
        ax.text(xi, v * 1.06, f"{int(v)}", ha="center", va="bottom",
                fontsize=6.5)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=6)
    ax.set_yscale("log")
    ax.set_ylim(top=max(values) * 2.2)
    ax.set_ylabel("Peptides measured at more than one pH")
    fold = max(values) / min(values)
    ax.annotate("", xy=(len(values) - 1, min(values) * 1.5),
                xytext=(0, max(values) * 0.7),
                arrowprops={"arrowstyle": "->", "linewidth": 0.6,
                            "color": E.COLORS["grey"],
                            "shrinkA": 2, "shrinkB": 2})
    ax.text((len(values) - 1) / 2, max(values) * 0.95,
            f"{sig(fold, 2)}-fold", fontsize=6.5, ha="center",
            color=E.COLORS["grey"])
    return fig, "line", f"{sig(fold, 2)}-fold between the ends"


def figS2() -> tuple:
    """A model's R-squared cannot be read without the ceiling beside it."""
    d = read_json("train_summary.json")
    mc = d.get("measurement_ceiling") or {}
    if "r2_ceiling" not in mc:
        raise Missing("measurement_ceiling.r2_ceiling in "
                      "reports/train_summary.json")
    ceiling = float(mc["r2_ceiling"])
    cv = read_csv("cv_results.csv")
    best = cv.loc[cv["R2"].idxmax()]

    fig = E.figure("single", height_mm=62)
    ax = fig.subplots()
    E.no_gridlines(ax)
    ax.bar([0], [float(best["R2"])], width=0.5, color=E.COLORS["blue"],
           edgecolor="none", label=f"best model ({best['model']})")
    ax.bar([1], [ceiling], width=0.5, color=E.COLORS["grey"],
           edgecolor="none", label="measurement ceiling")
    for xi, v in ((0, float(best["R2"])), (1, ceiling)):
        ax.text(xi, v + 0.012, sig(v, 2), ha="center", va="bottom",
                fontsize=6.5)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["achieved", "attainable"])
    ax.set_ylim(0, max(ceiling * 1.25, 0.2))
    ax.set_ylabel(r"$R^2$ (grouped by sequence-identity cluster)")
    ax.legend(loc="upper left", fontsize=6)
    return fig, "line", (f"replicate SD {sig(mc.get('median_replicate_sd'))} "
                         f"log10 units")


def figS3() -> tuple:
    """What the correction buys a predictive model, and where."""
    d = read_json("activity_correction_experiment.json")
    e2 = d.get("E2_ml") or {}
    interp = e2.get("interpolation") or {}
    extrap = e2.get("extrapolation") or {}
    if not interp or not extrap:
        raise Missing("E2_ml.interpolation/extrapolation in "
                      "activity_correction_experiment.json")

    fig = E.figure("single", height_mm=62)
    ax = fig.subplots()
    E.no_gridlines(ax)
    groups = ("interpolation", "extrapolation")
    width = 0.34
    x = np.arange(len(groups))
    for j, which in enumerate(("naive", "corrected")):
        vals = [float(interp[which]), float(extrap[which])]
        ax.bar(x + (j - 0.5) * width, vals, width=width,
               color=(E.COLORS["red"] if which == "naive"
                      else E.COLORS["blue"]),
               edgecolor="none", label=which)
    ax.set_xticks(x)
    ax.set_xticklabels(["within the\nsampled range",
                        "extrapolating in\nionic strength"], fontsize=6.5)
    ax.set_ylabel("RMSE (lower is better)")
    ax.legend(loc="upper left", fontsize=6)
    gain_i = 100 * e2["interpolation_delta"] / max(float(interp["naive"]), 1e-9)
    gain_e = 100 * e2["extrapolation_delta"] / max(float(extrap["naive"]), 1e-9)
    return fig, "line", (f"error reduction {pct(gain_i, 1)} within range, "
                         f"{pct(gain_e, 1)} extrapolating")


FIGURES = {
    "fig1": fig1, "fig2": fig2, "fig3": fig3, "fig4": fig4,
    "figS1": figS1, "figS2": figS2, "figS3": figS3,
}


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--outdir", default="figures")
    ap.add_argument("--only", nargs="+", choices=sorted(FIGURES),
                    help="generate only these")
    ap.add_argument("--no-titles", dest="titles", action="store_false",
                    help="omit the title drawn on each figure. Elsevier "
                         "sets captions as text below the artwork and asks "
                         "that the artwork carry no title of its own, so "
                         "use this for the files you submit")
    ap.add_argument("--formats", nargs="+",
                    default=["png", "svg", "pdf", "tiff"],
                    choices=["png", "svg", "pdf", "tiff", "eps"])
    args = ap.parse_args()

    note = E.apply_style()
    log.info("Font: %s", note)
    log.info("Gridlines: off in every figure")
    log.info("Resolution: line art %d dpi, combination %d dpi "
             "(Elsevier artwork instructions)", E.DPI["line"],
             E.DPI["combination"])
    log.info("")

    outdir = REPO_ROOT / args.outdir
    wanted = args.only or sorted(FIGURES, key=lambda k: (k[3:4] == "S", k))
    made, skipped = 0, []

    for name in wanted:
        try:
            fig, kind, note = FIGURES[name]()
        except Missing as exc:
            skipped.append((name, str(exc)))
            log.warning("%-6s SKIPPED -- needs %s", name, exc)
            continue
        if args.titles and name in TITLES:
            # suptitle, not ax.set_title: several figures have two panels
            # and a per-axes title would label only one of them.
            fig.suptitle(TITLES[name], fontsize=8.0, fontweight="bold",
                         x=0.0, ha="left")
        written = E.save_figure(fig, name, outdir, kind=kind,
                                formats=tuple(args.formats))
        size_mm = E.WIDTH_MM["double"] if kind == "combination" else None
        log.info("%-6s %-12s %s", name, kind,
                 ", ".join(sorted(written)))
        if note:
            log.info("       %s", note)
        made += 1
        del size_mm

    # Captions are written whether or not titles are drawn, because the
    # manuscript needs them either way.
    #
    # Scope is every figure whose files are PRESENT in the output directory,
    # not merely those produced by this run. A run with --only used to
    # rewrite captions.md with just that figure, silently discarding the
    # captions for the other six: regenerating one figure must not destroy
    # the document describing the rest.
    just_made = {n for n in wanted if n not in {s for s, _ in skipped}}
    on_disk = {n for n in FIGURES
               if any((outdir / f"{n}.{f}").exists() for f in args.formats)}
    produced = [n for n in FIGURES if n in (just_made | on_disk)]
    if produced:
        lines = ["# Figure captions", ""]
        for n in produced:
            lines.append(f"**{NUMBERS.get(n, n)}.** "
                         f"{CAPTIONS.get(n, '(caption not written)')}")
            lines.append("")
        (outdir / "captions.md").write_text("\n".join(lines))
        log.info("")
        log.info("captions.md written for %d figure(s)", len(produced))

    log.info("")
    log.info("%d figure(s) written to %s", made, outdir)
    if args.titles:
        log.info("Titles are drawn on the figures. For submission, "
                 "re-run with --no-titles:")
        log.info("    Elsevier sets the caption as text below the artwork "
                 "and asks that")
        log.info("    the artwork itself carry no title.")
    if skipped:
        log.info("%d skipped, each needing a report that has not been "
                 "produced:", len(skipped))
        for name, why in skipped:
            log.info("    %-6s %s", name, why)
        log.info("No figure was drawn from remembered numbers.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
