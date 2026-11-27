#!/usr/bin/env python3
"""Recover unreported assay pH, then fit the interaction model to real data.

The problem this addresses
--------------------------
Published peptide/organic-acid checkerboards almost never state the pH at
which they were run. In the curated set shipped with this repo, zero of eight
rows report one -- in a literature whose entire subject is the interaction
between a peptide and an acid. Without pH, the speciation model has no input
and the measurements cannot be used.

They are not lost, though. In a checkerboard the acid dose largely determines
the pH: a known concentration of a known acid in a medium of known buffer
capacity sits at a pH the equilibrium chemistry fixes. The solver in this
package computes exactly that. So the missing experimental variable can be
reconstructed from what the paper does report.

That reconstruction is an inference, not a measurement, and the dominant
uncertainty is the medium's buffer capacity, which papers also rarely state.
This script therefore brackets it rather than pretending to a single value:

    unbuffered   the acid alone in water -- the lowest pH the assay could have
    buffered     the acid against a phosphate-buffered broth -- the highest

The true assay pH lies between. Both ends are carried through the fit so the
sensitivity of every conclusion to that unknown is visible instead of hidden.

Usage
-----
    python scripts/fit_checkerboard.py
    python scripts/fit_checkerboard.py --require-verified
    python scripts/fit_checkerboard.py --buffer-mM 20
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

import pandas as pd  # noqa: E402

from speciamp.speciation import (  # noqa: E402
    AcidComponent,
    Solution,
    free_pH,
    get_acid,
    speciate_at_pH,
)

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger("fit")

DATA = REPO_ROOT / "data" / "external" / "checkerboard_literature.csv"

# Densities/molar masses for converting the percentage units the food
# literature reports into mol/L.
PERCENT_CONVERSIONS = {
    # % w/v -> g per 100 mL -> g/L -> mol/L
    "percent_w_v": lambda pct, mw: pct * 10.0 / mw,
    # % v/v for lactic acid: 1.209 g/mL neat
    "percent_v_v": lambda pct, mw: pct * 10.0 * 1.209 / mw,
}


def to_molar(value: float, unit: str, mw: float) -> float | None:
    """Convert a reported single-agent MIC to mol/L."""
    if pd.isna(value) or pd.isna(unit):
        return None
    unit = str(unit).strip().lower()
    if unit in PERCENT_CONVERSIONS:
        return PERCENT_CONVERSIONS[unit](float(value), mw)
    if unit in ("ug/ml", "mg/l"):
        return float(value) * 1e-3 / mw
    if unit in ("mg/ml", "g/l"):
        return float(value) / mw
    if unit in ("um", "µm"):
        return float(value) * 1e-6
    if unit == "mm":
        return float(value) * 1e-3
    return None


def bracket_ph(acid_name: str, c_total_M: float,
               medium_ph: float = 7.0) -> tuple[float, float]:
    """(low, high) pH bracket for an acid dose in a medium of unknown buffering.

    The two ends are the physical limits, which needs no assumption about the
    buffer at all:

        low   the acid alone in water, from charge balance -- the most acidic
              the assay could possibly be, since any buffer only resists the
              drop
        high  the medium's nominal pH -- the least acidic it could be, which
              would require the buffer to absorb the acid completely

    An earlier version tried to model the buffer explicitly as phosphate and
    got the bracket backwards: it built the buffer from H3PO4/H2PO4-, which
    sits at pKa1 = 2.15, so the "buffered" bound came out MORE acidic than the
    unbuffered one. A neutral phosphate buffer is H2PO4-/HPO4(2-) at
    pKa2 = 7.2, which the single-salt AcidComponent cannot express. Bracketing
    by physical limits avoids the modelling error entirely and cannot be wrong
    in direction.

    At MIC-level acid doses the truth usually sits near the low end: 20 mM
    citric acid against a 20 mM phosphate buffer overwhelms it.
    """
    acid = get_acid(acid_name)
    unbuffered = Solution(
        components=[AcidComponent(acid=acid, c_acid=c_total_M)],
        background_salt_M=0.0,
    )
    try:
        lo = free_pH(unbuffered)
    except ValueError:
        lo = float("nan")
    return float(lo), float(medium_ph)


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=DATA)
    ap.add_argument("--medium-ph", type=float, default=7.0,
                    help="nominal pH of the assay medium, used as the upper "
                         "bound of the recovered-pH bracket (default 7.0)")
    ap.add_argument("--require-verified", action="store_true",
                    help="use only rows marked verified=yes")
    args = ap.parse_args()

    if not args.data.exists():
        log.error("no curated data at %s", args.data)
        return 1
    df = pd.read_csv(args.data, comment="#")
    log.info("loaded %d rows from %s\n", len(df), args.data.name)

    n_verified = int((df["verified"].astype(str).str.lower() == "yes").sum())
    if args.require_verified:
        df = df[df["verified"].astype(str).str.lower() == "yes"]
        if df.empty:
            log.error("No verified rows. Every row ships as verified=no until "
                      "it has been checked against the paper's full text.")
            log.error("Check them, set verified=yes, and re-run. Running "
                      "without --require-verified treats the set as a "
                      "worklist rather than as data.")
            return 1

    two = df[df["n_agents"] == 2].copy()
    log.info("=" * 70)
    log.info("DATASET")
    log.info("=" * 70)
    log.info("  rows total            %d", len(df))
    log.info("  two-agent rows        %d  (usable for a pairwise fit)", len(two))
    log.info("  three-agent rows      %d  (excluded: FICI is not comparable)",
             int((df["n_agents"] == 3).sum()))
    log.info("  verified against text  %d", n_verified)
    log.info("  stating an assay pH    %d", int(df["ph"].notna().sum()))

    if df["ph"].notna().sum() == 0:
        log.info("")
        log.info("  NOT ONE row reports the pH it was measured at. In a")
        log.info("  literature about peptide-acid interaction, that is the")
        log.info("  single most important missing variable, and it is missing")
        log.info("  everywhere. Recovering it below is the only way these")
        log.info("  measurements can be used at all.")

    # ---- pH recovery ----------------------------------------------------
    log.info("")
    log.info("=" * 70)
    log.info("RECOVERED pH (from the reported acid dose)")
    log.info("=" * 70)
    log.info("  %-14s %10s   %-18s %s", "acid", "dose", "pH bracket", "undissoc. frac")
    log.info("  " + "-" * 66)

    rows = []
    for r in two.itertuples():
        if pd.isna(r.mic_acid) or pd.isna(r.mic_acid_unit):
            log.info("  %-14s %10s   %-18s %s", r.acid, "not given",
                     "cannot recover", "-")
            continue
        acid = get_acid(r.acid)
        c = to_molar(r.mic_acid, r.mic_acid_unit, acid.mw)
        if c is None:
            log.info("  %-14s %10s   %-18s %s", r.acid, str(r.mic_acid_unit),
                     "unit not convertible", "-")
            continue
        lo, hi = bracket_ph(acid.name, c, args.medium_ph)
        frac_lo = speciate_at_pH(
            Solution.simple(acid.name, c), lo).undissociated_fraction(acid.name)
        frac_hi = speciate_at_pH(
            Solution.simple(acid.name, c), hi).undissociated_fraction(acid.name)
        log.info("  %-14s %7.1f mM   %4.2f  to  %4.2f      %.3f to %.3f",
                 acid.name, c * 1e3, lo, hi, frac_lo, frac_hi)
        rows.append({
            "peptide": r.peptide, "acid": acid.name, "organism": r.organism,
            "fici": r.fici, "acid_M": c,
            "ph_low": lo, "ph_high": hi,
            "undissoc_frac_low": frac_lo, "undissoc_frac_high": frac_hi,
        })

    if not rows:
        log.info("")
        log.error("No row carried both an acid MIC and a convertible unit, so")
        log.error("no pH could be recovered and no fit is possible.")
        log.error("")
        log.error("Next step is full-text extraction: the single-agent MICs")
        log.error("and their units are in the papers' tables, not their")
        log.error("abstracts. Fill mic_acid/mic_acid_unit in the CSV.")
        return 1

    rec = pd.DataFrame(rows)
    out = REPO_ROOT / "reports"
    out.mkdir(exist_ok=True)
    rec.to_csv(out / "checkerboard_recovered_ph.csv", index=False)

    log.info("")
    log.info("  The bracket spans the physical limits: the acid unbuffered at")
    log.info("  one end, fully buffered at the medium's nominal pH at the")
    log.info("  other. The papers state neither the pH nor the buffer, so the")
    log.info("  truth is somewhere inside, and at MIC-level doses usually near")
    log.info("  the acidic end. Read every conclusion across the whole range.")

    # ---- what a fit would need ------------------------------------------
    log.info("")
    log.info("=" * 70)
    log.info("FIT READINESS")
    log.info("=" * 70)
    n_fit = len(rec)
    N_MIN = 12
    log.info("  rows with recovered pH   %d", n_fit)
    log.info("  free parameters          2  (gamma_syn, gamma_ant)")
    log.info("  rows needed for a fit    %d  (6 per parameter)", N_MIN)

    if n_fit < N_MIN:
        log.info("")
        log.info("  NOT ENOUGH DATA TO FIT. %d rows against 2 parameters would", n_fit)
        log.info("  produce an answer, and that answer would be an artefact of")
        log.info("  whichever rows happened to be transcribed first.")
        log.info("")
        log.info("  To reach a fittable set, extract from full text:")
        log.info("    - single-agent MICs for BOTH agents, with units")
        log.info("    - the assay pH if stated anywhere in the methods")
        log.info("    - the medium and its buffer, for the pH bracket")
        log.info("    - the combination concentrations, not just the FICI")
        log.info("")
        log.info("  Naimi 2022 (10.1128/spectrum.00406-21) has been extracted")
        log.info("  from full text: six two-agent pairs with both single-agent")
        log.info("  MICs, now marked verified. It states NO assay pH and does")
        log.info("  not name the assay medium, calling it only \"appropriate")
        log.info("  medium\", so its rows still need a recovered pH bracket.")
        log.info("")
        log.info("  HIGHEST-VALUE REMAINING TARGET, because it states pH:")
        log.info("    Lysozyme + 5 organic acids vs L. monocytogenes")
        log.info("    J Food Prot 2016;79(12):2184-9, 10.4315/0362-028X.JFP-16-156")
        log.info("    Abstract confirms: lysozyme MIC 25000 mg/L, acetic 625,")
        log.info("    citric/lactic/malic/succinic 1250 each, all five")
        log.info("    combinations synergistic. It carries a table of FICI with")
        log.info("    the MEASURED pH of acid-adjusted BHI, which would be the")
        log.info("    first pH-stating rows in this dataset.")
        log.info("    NOT entered: the FICI/pH table was only partly legible")
        log.info("    from secondary sources and the combination column could")
        log.info("    not be assigned to an agent with confidence. Needs full")
        log.info("    text. Note lysozyme is a 129-residue protein, not an AMP,")
        log.info("    so adding it also means deciding whether it belongs in")
        log.info("    the peptide library at all.")
        log.info("")
        log.info("  Still only partly extracted:")
        log.info("    Zhao 2017 Food Addit Contam A 34:12   (nisin + citric)")
        log.info("    Sci Tech Asia, nisin + citric vs Lm 10403S")
    else:
        log.info("  Ready to fit.")

    log.info("")
    log.info("wrote %s", out / "checkerboard_recovered_ph.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
