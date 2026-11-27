#!/usr/bin/env python3
"""Predict peptide-acid interaction across pH. The project's end product.

Given a peptide, an acid, and the conditions of a food matrix, this returns the
predicted fractional inhibitory concentration index (FICI) as a function of pH,
the pH at which the combination is most synergistic, and the speciation and
charge state that explain why.

The prediction is speciation-aware end to end: at every pH the acid's
dissociation ladder is solved with activity-corrected conditional pKa at the
solution's own ionic strength, and the peptide's net charge is recomputed from
its titration curve. Nothing about the pH response is interpolated from a
training set, which is why the model can be evaluated at pH values no
measurement exists for (see scripts/experiment_ph_extrapolation.py).

Model parameters
----------------
Without --params the model runs on documented default parameters that are
ILLUSTRATIVE, not fitted to your system. They produce physically sensible
shapes and the right qualitative behaviour, but the absolute FICI values should
not be quoted. Fit the model to your own checkerboard data and pass the result
with --params to get numbers you can defend.

Usage
-----
    # Single pair across pH
    python scripts/predict.py --peptide nisin_A --acid lactic

    # A cheese-like matrix, calcium lactate rather than sodium
    python scripts/predict.py --peptide nisin_A --acid lactic \\
        --acid-mM 50 --salt-fraction 0.5 --cation Ca --nacl-mM 150 --temp-c 8

    # Screen every peptide against every acid, write a ranked table
    python scripts/predict.py --screen --out reports/screen.csv

    # Use parameters fitted to your own data
    python scripts/predict.py --peptide nisin_A --acid lactic \\
        --params reports/fitted_params.json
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

from speciamp.models import (  # noqa: E402
    FICI_SUPREMUM,
    FICI_SYNERGY,
    MechanisticInteractionModel,
    MechanisticParams,
)
from speciamp.peptide.library import get_peptide, list_peptides  # noqa: E402
from speciamp.speciation import get_acid, list_acids  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger("predict")

# Illustrative defaults. See the module docstring: these are not fitted to any
# particular organism and exist so the tool runs out of the box.
# gamma_syn 15 places the strongest predicted synergy near FICI ~0.37 for a
# typical cationic bacteriocin meeting a mostly-undissociated acid, which is
# the magnitude reported in published peptide/organic-acid checkerboards.
# gamma_ant 0.5 gives MILD antagonism (FICI ~1.2) at neutrality from
# carboxylate ion-pairing. Larger values drive gamma below -1 and pin FICI at
# the ray's cap of 2.0 across the whole neutral range, which is not credible.
DEFAULT_PARAMS = MechanisticParams(
    log10_mic_p_ref=-5.0, alpha=0.25, log10_mic_ha=-2.30,
    gamma_syn=15.0, gamma_ant=0.5, z_ref=3.0,
)


def load_params(path: str | None) -> tuple[MechanisticParams, bool]:
    """Return (parameters, is_fitted)."""
    if not path:
        return DEFAULT_PARAMS, False
    data = json.loads(Path(path).read_text())
    if "parameters" in data:
        data = data["parameters"]
    known = set(MechanisticParams.__dataclass_fields__)
    kw = {k: float(v) for k, v in data.items() if k in known}
    missing = known - set(kw)
    if missing:
        log.warning("params file lacks %s; using defaults for those",
                    sorted(missing))
    return MechanisticParams(**{**DEFAULT_PARAMS.__dict__, **kw}), True


def predict_pair(model, peptide, acid, args) -> pd.DataFrame:
    grid = np.arange(args.ph_min, args.ph_max + 1e-9, args.ph_step)
    return model.ph_response(
        peptide=peptide, acid=acid, ph_grid=grid,
        pep_conc_M=args.peptide_uM * 1e-6,
        acid_total_M=args.acid_mM * 1e-3,
        fraction_as_salt=args.salt_fraction,
        cation=args.cation,
        nacl_M=args.nacl_mM * 1e-3,
        temperature_K=args.temp_c + 273.15,
        target_group=args.target,
    )


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--peptide", default="nisin_A",
                    help=f"one of: {', '.join(list_peptides())}")
    ap.add_argument("--acid", default="lactic",
                    help=f"one of: {', '.join(list_acids())}")
    ap.add_argument("--screen", action="store_true",
                    help="every peptide x acid combination, ranked")
    ap.add_argument("--peptide-uM", type=float, default=2.0,
                    help="peptide concentration, micromolar (default 2)")
    ap.add_argument("--acid-mM", type=float, default=50.0,
                    help="total acid concentration, millimolar (default 50)")
    ap.add_argument("--salt-fraction", type=float, default=0.5,
                    help="fraction of the acid added as its salt (default 0.5)")
    ap.add_argument("--cation", default="Na",
                    help="salt counter-ion: Na, K, Ca, Mg, Zn (default Na)")
    ap.add_argument("--nacl-mM", type=float, default=150.0,
                    help="background NaCl, millimolar (default 150)")
    ap.add_argument("--temp-c", type=float, default=25.0,
                    help="temperature in Celsius (default 25)")
    ap.add_argument("--target", default="gram_positive",
                    choices=["gram_positive", "gram_negative", "fungus", "unknown"])
    ap.add_argument("--ph-min", type=float, default=3.5)
    ap.add_argument("--ph-max", type=float, default=7.5)
    ap.add_argument("--ph-step", type=float, default=0.1)
    ap.add_argument("--params", default=None,
                    help="JSON of fitted parameters; omit to use illustrative defaults")
    ap.add_argument("--out", default=None, help="write results to this CSV")
    ap.add_argument("--no-figure", action="store_true")
    args = ap.parse_args()

    params, fitted = load_params(args.params)
    model = MechanisticInteractionModel(params=params)

    if not fitted:
        log.warning(
            "\n*** Running on ILLUSTRATIVE default parameters. ***\n"
            "    Shapes and optimal-pH locations are meaningful; absolute FICI\n"
            "    values are not. Fit to your own checkerboard data and pass\n"
            "    --params before quoting any number from this.\n")

    # ---------------- screen mode ----------------
    if args.screen:
        rows = []
        peptides = [p for p in list_peptides() if get_peptide(p).sequence]
        acids = ["lactic", "acetic", "citric", "propionic", "sorbic",
                 "benzoic", "malic", "tartaric"]
        log.info("Screening %d peptides x %d acids ...", len(peptides), len(acids))
        for pep in peptides:
            for acid in acids:
                try:
                    resp = predict_pair(model, pep, acid, args)
                except Exception as exc:  # noqa: BLE001
                    log.warning("  %s x %s failed: %s", pep, acid, exc)
                    continue
                i = int(np.argmin(resp["fici"].to_numpy()))
                rows.append({
                    "peptide": pep, "acid": acid,
                    "optimal_pH": float(resp["pH"].iloc[i]),
                    "min_FICI": float(resp["fici"].iloc[i]),
                    "interpretation": str(resp["interpretation"].iloc[i]),
                    "pep_charge_at_opt": float(resp["pep_charge"].iloc[i]),
                    "undissoc_mM_at_opt": float(resp["acid_undissoc_M"].iloc[i]) * 1e3,
                })
        table = pd.DataFrame(rows).sort_values("min_FICI").reset_index(drop=True)
        n_edge = int((table["optimal_pH"] <= args.ph_min + 1e-9).sum())
        print("\nTop 20 combinations by predicted synergy:\n")
        print(table.head(20).to_string(index=False,
                                       float_format=lambda v: f"{v:.4g}"))
        out = Path(args.out) if args.out else (
            Path(os.environ.get("SPECIAMP_DATA", REPO_ROOT)) / "reports" / "screen.csv")
        out.parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(out, index=False)
        log.info("\nWrote %s (%d rows)", out, len(table))
        if n_edge:
            log.warning(
                "%d of %d optima sit at the pH floor of the scan (%.2f). Both "
                "drivers improve monotonically toward low pH and the model has "
                "no term for peptide denaturation, acid solubility or product "
                "acceptability, so read those as 'as acidic as the product "
                "allows' rather than as turning points.",
                n_edge, len(table), args.ph_min)
        if not fitted:
            log.warning("Ranking is comparative and usable; absolute FICI is not.")
        return 0

    # ---------------- single pair ----------------
    pep = get_peptide(args.peptide)
    acid = get_acid(args.acid)
    resp = predict_pair(model, args.peptide, args.acid, args)
    i = int(np.argmin(resp["fici"].to_numpy()))

    print(f"\n{'=' * 70}")
    print(f" {pep.name}  x  {acid.name}")
    print(f"{'=' * 70}")
    print(f"  peptide           {args.peptide_uM:g} uM"
          f"   ({pep.length} residues, {pep.sequence.count('H')} His)"
          if pep.sequence else f"  peptide           {args.peptide_uM:g} uM")
    print(f"  acid              {args.acid_mM:g} mM total, "
          f"{args.salt_fraction:.0%} as {args.cation} salt "
          f"(pKa1 {acid.pka[0]:.3f})")
    print(f"  background        {args.nacl_mM:g} mM NaCl, {args.temp_c:g} C")
    print(f"  target            {args.target}")

    at_edge = i in (0, len(resp) - 1)
    label = "lowest FICI in range" if at_edge else "predicted optimum"
    print(f"\n  {label}: pH {resp['pH'].iloc[i]:.2f}  ->  "
          f"FICI {resp['fici'].iloc[i]:.3f}  ({resp['interpretation'].iloc[i]})")
    if at_edge:
        print("    NOTE: this sits at the edge of the scanned pH range, so it is a")
        print("    boundary, not a turning point. Both interaction drivers improve")
        print("    monotonically toward low pH; the model has no term for peptide")
        print("    denaturation, acid solubility or product acceptability, which are")
        print("    what actually set the floor. Treat it as 'as acidic as the product")
        print("    allows', and widen --ph-min only if that is chemically meaningful.")
    print(f"    peptide charge there      {resp['pep_charge'].iloc[i]:+.2f}")
    print(f"    undissociated acid there  "
          f"{resp['acid_undissoc_M'].iloc[i] * 1e3:.3f} mM")

    syn = resp[resp["fici"] <= FICI_SYNERGY]
    if len(syn):
        print(f"    synergy window            pH {syn['pH'].min():.2f} "
              f"to {syn['pH'].max():.2f}")
    else:
        print("    synergy window            none predicted in this range")

    step = max(1, len(resp) // 20)
    show = resp.iloc[::step].copy()
    show["undissoc_mM"] = show["acid_undissoc_M"] * 1e3
    print("\n" + show[["pH", "fici", "interpretation", "pep_charge",
                       "undissoc_mM"]].to_string(
        index=False, float_format=lambda v: f"{v:.4g}"))

    # Labels follow the food/bacteriocin convention. State the structural limit
    # here, where the labels are read, so that an absence of antagonism is not
    # mistaken for a result: the isobole confines FICI to (0, 2) and both
    # conventions place antagonism at or above 2.0.
    print(f"\n  Bands: food/bacteriocin convention (synergy <= {FICI_SYNERGY},"
          " partial synergy <= 0.75, additive <= 1.0,")
    print(f"  indifference < {FICI_SUPREMUM:.1f}). Antagonism cannot appear in"
          " this column: FICI = 2(sqrt(1+g)-1)/g")
    print("  lies in the open interval (0, 2) for all g > -1, so the label is"
          " unreachable by construction.")
    print("  Report its absence as a property of the model, never as an"
          " observation.")

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        resp.to_csv(args.out, index=False)
        log.info("\nWrote %s", args.out)

    if not args.no_figure:
        _figure(resp, pep.name, acid.name,
                Path(os.environ.get("SPECIAMP_DATA", REPO_ROOT)) / "reports"
                / f"predict_{pep.name}_{acid.name}.png")
    return 0


def _figure(resp, pep_name: str, acid_name: str, path: Path) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax1 = plt.subplots(figsize=(7, 4.2))
    ax1.plot(resp["pH"], resp["fici"], color="#1f4e79", lw=2, label="predicted FICI")
    ax1.axhline(FICI_SYNERGY, ls="--", color="#c00", lw=1)
    ax1.text(resp["pH"].iloc[2], FICI_SYNERGY * 1.05, "synergy threshold",
             color="#c00", fontsize=8)
    i = int(np.argmin(resp["fici"].to_numpy()))
    ax1.plot(resp["pH"].iloc[i], resp["fici"].iloc[i], "o", color="#c00", ms=7)
    ax1.annotate(f"optimum pH {resp['pH'].iloc[i]:.2f}",
                 (resp["pH"].iloc[i], resp["fici"].iloc[i]),
                 textcoords="offset points", xytext=(8, 10), fontsize=9)
    ax1.set_xlabel("pH")
    ax1.set_ylabel("FICI (lower = more synergistic)")
    ax1.set_yscale("log")
    ax1.grid(alpha=0.3)

    ax2 = ax1.twinx()
    ax2.plot(resp["pH"], resp["acid_undissoc_M"] * 1e3, color="#2a9d8f",
             lw=1.2, ls=":", label="undissociated acid (mM)")
    ax2.plot(resp["pH"], resp["pep_charge"], color="#e76f51",
             lw=1.2, ls="-.", label="peptide net charge")
    ax2.set_ylabel("undissociated acid (mM) / peptide charge")

    lines = ax1.get_lines()[:1] + ax2.get_lines()
    ax1.legend(lines, [ln.get_label() for ln in lines],
               loc="upper center", frameon=False, fontsize=8, ncol=3)
    ax1.set_title(f"{pep_name} + {acid_name}: co-titration sets the optimum",
                  fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    log.info("Wrote %s", path)


if __name__ == "__main__":
    raise SystemExit(main())
