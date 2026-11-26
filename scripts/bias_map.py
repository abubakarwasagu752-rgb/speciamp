#!/usr/bin/env python3
"""Quantify the ionic-strength bias in undissociated-acid estimates.

What this computes and why it is the paper's anchor figure
----------------------------------------------------------
Predictive food microbiology expresses weak-acid inhibition through the
undissociated acid concentration [HA], computed from Henderson-Hasselbalch with
*thermodynamic* pKa values. Real food matrices run at ionic strengths of
roughly 0.02 M (soft drinks) to 0.6 M (brines). At those ionic strengths the
conditional pKa sits below the thermodynamic value, so the literature
calculation systematically **overestimates** [HA] at any given pH.

That matters because the direction of the error is not neutral. If a study
measures inhibition and attributes it to an [HA] that is too high, the
*inferred* minimum inhibitory concentration of undissociated acid comes out too
high as well. Published MIC_HA values -- the numbers a formulator uses to set
an acid dose -- therefore carry a systematic upward bias whose size nobody has
quantified.

This script maps that bias across the realistic food parameter space:

  - every registered food acid
  - pH 2.5 to 7.5
  - ionic strength 0.01 to 0.6 M
  - a set of representative food matrices at their own pH and I

It needs no network, no database and no peptide data, so it runs before either
gate and its result does not depend on how those gates land.

Outputs
-------
reports/bias_map.csv              full grid
reports/bias_by_food_matrix.csv   bias at representative food conditions
reports/bias_summary.txt          headline numbers for the manuscript
reports/fig_bias_map.png          anchor figure

Usage
-----
    python scripts/bias_map.py
    python scripts/bias_map.py --acids lactic,acetic,citric --no-figure
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from speciamp.speciation import (  # noqa: E402
    Solution,
    get_acid,
    list_acids,
    speciate_at_pH,
)

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger("bias")


# ---------------------------------------------------------------------------
# Representative food matrices
# ---------------------------------------------------------------------------
# Illustrative rather than authoritative: pH and ionic strength vary widely
# within every category. They are included so the abstract bias surface can be
# read at conditions a food scientist recognises. Ionic strength is estimated
# chiefly from added NaCl (1% w/v NaCl = 0.171 M) plus a nominal contribution
# from buffering salts, and each entry should be replaced with measured values
# for any specific product before it is quoted.

FOOD_MATRICES: list[dict] = [
    {"matrix": "carbonated soft drink", "pH": 3.0, "ionic_strength_M": 0.02,
     "typical_acid": "citric"},
    {"matrix": "fruit juice", "pH": 3.5, "ionic_strength_M": 0.03,
     "typical_acid": "citric"},
    {"matrix": "acidified dressing / mayonnaise", "pH": 3.8,
     "ionic_strength_M": 0.12, "typical_acid": "acetic"},
    {"matrix": "brined / fermented vegetables", "pH": 3.8,
     "ionic_strength_M": 0.50, "typical_acid": "lactic"},
    {"matrix": "bakery filling", "pH": 4.5, "ionic_strength_M": 0.10,
     "typical_acid": "sorbic"},
    {"matrix": "fresh / soft cheese", "pH": 5.2, "ionic_strength_M": 0.15,
     "typical_acid": "lactic"},
    {"matrix": "processed cheese", "pH": 5.7, "ionic_strength_M": 0.30,
     "typical_acid": "citric"},
    {"matrix": "fermented sausage", "pH": 5.0, "ionic_strength_M": 0.35,
     "typical_acid": "lactic"},
    {"matrix": "cured / RTE meat", "pH": 6.2, "ionic_strength_M": 0.30,
     "typical_acid": "lactic"},
    {"matrix": "cooked poultry, marinated", "pH": 6.4,
     "ionic_strength_M": 0.25, "typical_acid": "acetic"},
]


def undissociated_pair(
    acid: str, pH: float, ionic_strength_M: float,
    c_total_M: float = 0.05, temperature_K: float = 298.15,
) -> tuple[float, float, float]:
    """Return (corrected [HA], naive [HA], conditional pKa1) in mol/L.

    Ionic strength is imposed through a background 1:1 electrolyte, which is
    how it arises in practice (NaCl, KCl, buffering salts). The acid itself is
    held at a fixed total concentration so the comparison isolates the
    activity correction rather than conflating it with a dose change.
    """
    kw = {"c_total_M": c_total_M, "nacl_M": ionic_strength_M,
          "temperature_K": temperature_K}
    corrected = Solution.simple(acid, activity_model="davies", **kw)
    naive = Solution.simple(acid, activity_model="none", **kw)

    res_c = speciate_at_pH(corrected, pH)
    res_n = speciate_at_pH(naive, pH)
    name = get_acid(acid).name
    return (
        res_c.undissociated(name),
        res_n.undissociated(name),
        float(res_c.conditional_pka[name][0]),
    )


def build_grid(
    acids: list[str],
    ph_values: np.ndarray,
    ionic_values: np.ndarray,
    c_total_M: float = 0.05,
) -> pd.DataFrame:
    rows = []
    for acid in acids:
        a = get_acid(acid)
        for ph in ph_values:
            for ionic in ionic_values:
                corr, naive, pka_cond = undissociated_pair(
                    acid, float(ph), float(ionic), c_total_M
                )
                if naive <= 0:
                    continue
                rows.append({
                    "acid": a.name,
                    "n_protons": a.n_protons,
                    "pka1_thermo": a.pka[0],
                    "pka1_conditional": pka_cond,
                    "pka1_shift": pka_cond - a.pka[0],
                    "pH": float(ph),
                    "ionic_strength_M": float(ionic),
                    "undissoc_corrected_M": corr,
                    "undissoc_naive_M": naive,
                    # Positive = the literature calculation overestimates [HA]
                    "overestimate_pct": 100.0 * (naive - corr) / corr,
                    "ratio_naive_over_corrected": naive / corr,
                })
    return pd.DataFrame(rows)


def food_matrix_table(c_total_M: float = 0.05) -> pd.DataFrame:
    rows = []
    for m in FOOD_MATRICES:
        corr, naive, pka_cond = undissociated_pair(
            m["typical_acid"], m["pH"], m["ionic_strength_M"], c_total_M
        )
        rows.append({
            "matrix": m["matrix"],
            "acid": get_acid(m["typical_acid"]).name,
            "pH": m["pH"],
            "ionic_strength_M": m["ionic_strength_M"],
            "pka1_thermo": get_acid(m["typical_acid"]).pka[0],
            "pka1_conditional": round(pka_cond, 3),
            "undissoc_corrected_mM": round(corr * 1000, 4),
            "undissoc_naive_mM": round(naive * 1000, 4),
            "overestimate_pct": round(100.0 * (naive - corr) / corr, 2),
            # Below ~0.5 mM the undissociated acid cannot plausibly inhibit, so
            # the percentage is arithmetically large but operationally empty.
            "inhibitory_range": corr * 1000 >= 0.5,
        })
    df = pd.DataFrame(rows)
    return df.sort_values(["inhibitory_range", "overestimate_pct"],
                          ascending=[False, False])


def make_figure(grid: pd.DataFrame, path: Path, focus_acids: list[str]) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        log.warning("matplotlib unavailable; skipping figure")
        return

    focus = [a for a in focus_acids if a in set(grid["acid"])][:3]
    if not focus:
        return

    fig, axes = plt.subplots(1, len(focus) + 1,
                             figsize=(4.2 * (len(focus) + 1), 3.8))
    if len(focus) + 1 == 1:
        axes = [axes]

    # Panels: bias surface per acid
    _vis = grid[grid["acid"].isin(focus)]
    _vis = _vis[_vis["undissoc_corrected_M"] * 1000 >= 0.5]
    vmax = float(_vis["overestimate_pct"].quantile(0.99)) if len(_vis) else 100.0
    for ax, acid in zip(axes[:-1], focus, strict=False):
        sub = grid[grid["acid"] == acid]
        # Mask the region where [HA] is too small for the ratio to mean
        # anything, so the figure cannot imply a 1000% effect that is an
        # artefact of dividing by a near-zero denominator.
        sub = sub.copy()
        sub.loc[sub["undissoc_corrected_M"] * 1000 < 0.5, "overestimate_pct"] = np.nan
        piv = sub.pivot_table(index="ionic_strength_M", columns="pH",
                              values="overestimate_pct", dropna=False)
        im = ax.pcolormesh(piv.columns.values, piv.index.values, piv.values,
                           shading="auto", cmap="viridis", vmin=0, vmax=vmax)
        ax.set_xlabel("pH")
        ax.set_ylabel("ionic strength (M)")
        ax.set_title(f"{acid}\n[HA] overestimate (%)", fontsize=10)
        ax.text(1.02, -0.17, "blank = [HA] < 0.5 mM (not inhibitory)",
                transform=ax.transAxes, fontsize=6.5, ha="right", color="0.35")
        fig.colorbar(im, ax=ax)

    # Final panel: bias vs ionic strength at a fixed food-relevant pH
    ax = axes[-1]
    target_ph = 5.0
    for acid in focus:
        sub = grid[(grid["acid"] == acid)]
        sub = sub[sub["undissoc_corrected_M"] * 1000 >= 0.5]
        if sub.empty:
            continue
        nearest = sub.iloc[(sub["pH"] - target_ph).abs().argsort()[:1]]["pH"].item()
        line = sub[sub["pH"] == nearest].sort_values("ionic_strength_M")
        ax.plot(line["ionic_strength_M"], line["overestimate_pct"],
                marker="o", ms=3, label=acid)
    ax.set_xlabel("ionic strength (M)")
    ax.set_ylabel("[HA] overestimate (%)")
    ax.set_title(f"at pH {target_ph:.1f}", fontsize=10)
    ax.legend(frameon=False, fontsize=8)
    ax.grid(alpha=0.3)

    fig.suptitle(
        "Neglecting ionic strength overestimates undissociated acid, "
        "and therefore the inferred inhibitory dose",
        fontsize=11,
    )
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    log.info("wrote %s", path)


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--acids", default=None,
                    help="comma-separated acid names (default: all registered)")
    ap.add_argument("--c-total", type=float, default=0.05,
                    help="total acid concentration, mol/L (default 0.05)")
    ap.add_argument("--ph-min", type=float, default=2.5)
    ap.add_argument("--ph-max", type=float, default=7.5)
    ap.add_argument("--ph-steps", type=int, default=51)
    ap.add_argument("--ionic-min", type=float, default=0.01)
    ap.add_argument("--ionic-max", type=float, default=0.60)
    ap.add_argument("--ionic-steps", type=int, default=40)
    ap.add_argument("--window-mM", type=float, nargs=2, default=(0.5, 50.0),
                    metavar=("LO", "HI"),
                    help="[HA] range in mM treated as plausibly inhibitory; all "
                         "reported percentages are conditioned on it "
                         "(default 0.5 50)")
    ap.add_argument("--no-figure", action="store_true")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    out = Path(args.out or os.environ.get("SPECIAMP_DATA", REPO_ROOT)) / "reports"
    out.mkdir(parents=True, exist_ok=True)

    acids = ([a.strip() for a in args.acids.split(",")] if args.acids
             else list_acids())
    # Carbonic acid is a special case (open vs closed system) and phosphoric is
    # a buffer rather than a preservative; both are kept in the grid but are not
    # the focus of the food-preservative argument.
    log.info("Acids: %d   pH: %.1f-%.1f   I: %.2f-%.2f M   [acid]_total: %.3f M\n",
             len(acids), args.ph_min, args.ph_max,
             args.ionic_min, args.ionic_max, args.c_total)

    grid = build_grid(
        acids,
        np.linspace(args.ph_min, args.ph_max, args.ph_steps),
        np.linspace(args.ionic_min, args.ionic_max, args.ionic_steps),
        args.c_total,
    )
    grid.to_csv(out / "bias_map.csv", index=False)
    log.info("grid: %d rows -> %s", len(grid), out / "bias_map.csv")

    foods = food_matrix_table(args.c_total)
    foods.to_csv(out / "bias_by_food_matrix.csv", index=False)

    # ---- headline numbers -------------------------------------------------
    # CRITICAL: a relative error computed where [HA] is vanishingly small is
    # meaningless. At pH 7.5 citric acid carries ~1e-8 mM undissociated, and the
    # naive/corrected ratio there reaches 1500% while the absolute difference is
    # nil. Quoting that as a headline would be indefensible. Every reported
    # figure is therefore conditioned on [HA] lying inside the window where a
    # weak acid can actually inhibit.
    grid["undissoc_corrected_mM"] = grid["undissoc_corrected_M"] * 1000.0
    lo_mM, hi_mM = args.window_mM
    relevant = grid[(grid["undissoc_corrected_mM"] >= lo_mM)
                    & (grid["undissoc_corrected_mM"] <= hi_mM)]

    mono = relevant[relevant["n_protons"] == 1]
    poly = relevant[relevant["n_protons"] >= 2]
    food_band = relevant[(relevant["pH"] >= 4.0) & (relevant["pH"] <= 6.5)
                         & (relevant["ionic_strength_M"] >= 0.1)
                         & (relevant["ionic_strength_M"] <= 0.4)]

    # The maximum within the window tends to land exactly on its lower edge,
    # because relative bias grows as the undissociated fraction shrinks. That
    # is real physics, but quoting a maximum pinned to an arbitrary cutoff is
    # not informative. Report the worst case from well inside the window, where
    # the acid is unambiguously at an inhibitory level.
    core = relevant[relevant["undissoc_corrected_mM"] >= 4.0 * lo_mM]
    worst_pool = core if len(core) else relevant
    worst = (worst_pool.loc[worst_pool["overestimate_pct"].idxmax()]
             if len(worst_pool) else grid.iloc[0])
    by_acid = (relevant.groupby("acid")["overestimate_pct"]
               .agg(["median", "max"]).sort_values("median", ascending=False))

    # Document the excluded region rather than hiding it.
    negligible = grid[grid["undissoc_corrected_mM"] < lo_mM]

    lines = [
        "Ionic-strength bias in undissociated-acid estimates",
        "=" * 72,
        "",
        "Sign of the error: the Henderson-Hasselbalch calculation used in the",
        "predictive-microbiology literature OVERESTIMATES undissociated acid at",
        "every finite ionic strength, because the conditional pKa lies below the",
        "thermodynamic value. An inferred inhibitory [HA] is biased upward by the",
        "same proportion.",
        "",
        f"Grid: {len(grid)} conditions, {grid['acid'].nunique()} acids, "
        f"pH {args.ph_min}-{args.ph_max}, I {args.ionic_min}-{args.ionic_max} M",
        "",
        "SCOPE OF THE REPORTED FIGURES",
        "-" * 72,
        f"All percentages below are conditioned on [HA] lying between {lo_mM} and",
        f"{hi_mM} mM, the range in which a weak acid can plausibly inhibit",
        f"({len(relevant)} of {len(grid)} grid points).",
        "",
        f"The {len(negligible)} points with [HA] < {lo_mM} mM are EXCLUDED on purpose.",
        "A relative error is unbounded as the denominator goes to zero: at pH 7.5",
        "citric acid carries about 1e-8 mM undissociated, where the naive/corrected",
        "ratio exceeds 1400% while the absolute difference is nil. Those numbers are",
        "arithmetic artefacts, not findings, and must not be quoted.",
        "",
        "Overestimate of [HA] (%), inhibitory window only",
        "-" * 72,
        f"  all relevant conditions   median {relevant['overestimate_pct'].median():6.2f}   "
        f"p90 {relevant['overestimate_pct'].quantile(0.9):6.2f}   "
        f"p99 {relevant['overestimate_pct'].quantile(0.99):6.2f}",
        "",
        "  Quote the median and p90. The maximum is not a stable statistic here:",
        "  relative bias grows without bound as the undissociated fraction falls,",
        f"  so the largest value inside the window tends to sit on its {lo_mM} mM edge",
        "  and moves if that cutoff moves.",
        f"  monoprotic acids          median {mono['overestimate_pct'].median():6.2f}   "
        f"p90 {mono['overestimate_pct'].quantile(0.9):6.2f}",
        f"  polyprotic acids          median {poly['overestimate_pct'].median():6.2f}   "
        f"p90 {poly['overestimate_pct'].quantile(0.9):6.2f}",
        f"  food band (pH 4.0-6.5,    median {food_band['overestimate_pct'].median():6.2f}   "
        f"p90 {food_band['overestimate_pct'].quantile(0.9):6.2f}",
        "   I 0.1-0.4 M)",
        "",
        f"Worst case well inside the window ([HA] >= {4.0 * lo_mM:.1f} mM): "
        f"{worst['acid']} at pH {worst['pH']:.2f}, "
        f"I = {worst['ionic_strength_M']:.2f} M",
        f"  {worst['overestimate_pct']:.1f}% overestimate at "
        f"[HA] = {worst['undissoc_corrected_mM']:.3f} mM",
        f"  (conditional pKa1 {worst['pka1_conditional']:.3f} vs thermodynamic "
        f"{worst['pka1_thermo']:.3f})",
        "",
        "By acid, inhibitory window (median first; max is edge-sensitive)",
        "-" * 72,
        by_acid.round(2).to_string(),
        "",
        "At representative food conditions",
        "-" * 72,
        foods.to_string(index=False),
        "",
        "Interpretation",
        "-" * 72,
        "The bias grows with ionic strength and with the charge product of the",
        "dissociation step, so it is largest exactly where food preservation",
        "operates: salted, acidified products using polyprotic acids. Because the",
        "error is systematic and one-directional it does not average out across",
        "studies, and because it enters through a covariate rather than the",
        "response it leaves goodness-of-fit untouched. A model fitted with",
        "thermodynamic pKa will look well calibrated and still return an",
        "inhibitory acid concentration that is too high.",
    ]
    text = "\n".join(lines)
    (out / "bias_summary.txt").write_text(text + "\n")
    print("\n" + text + "\n")

    if not args.no_figure:
        make_figure(grid, out / "fig_bias_map.png",
                    focus_acids=["lactic", "acetic", "citric"])

    log.info("Done. Reports in %s", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
