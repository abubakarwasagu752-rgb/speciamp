#!/usr/bin/env python3
"""Find records that state BOTH a pH and an ionic strength.

Why this is the question that matters now
-----------------------------------------
This project's central claim is about ionic strength: that ignoring it biases
the undissociated-acid concentration, and that the bias propagates into MIC
prediction and shelf life. Every demonstration of that so far rests on either
synthetic ground truth or a propagation calculation. The pKa validation grounds
the first link in measured values, but nothing grounds the claim that the bias
changes an observed antimicrobial outcome.

The audit found 1318 records stating NaCl and 365 stating a discrete pH. If
those sets overlap -- and especially if any peptide was measured at several
salt concentrations with pH held fixed -- then the claim can be tested against
real measurements for the first time.

What counts as what
-------------------
Only ph_source == "explicit" is treated as a measured pH. Medium-inferred
values are nominal numbers attached to a medium name, and range midpoints come
from tolerance statements like "within pH 5-8", which is nobody's measurement.
Both are reported separately so the gap stays visible.

The prize, in order
-------------------
1. A peptide/organism pair measured at >=2 salt levels with pH FIXED.
   That isolates ionic strength and is a direct test of the correction.
2. A pair measured at >=2 pH levels with salt stated and fixed.
   Tests the speciation response with the activity term pinned.
3. A pair varying in both. Tests the full model, but confounded unless
   there are enough points to separate the axes.

Usage
-----
    python scripts/find_salt_ph_overlap.py
    python scripts/find_salt_ph_overlap.py --show 40
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

import pandas as pd  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger("overlap")

PARQUET = REPO_ROOT / "data" / "interim" / "dbaasp_records.parquet"
REQUIRED = ("ph", "ph_source", "ionic_strength_M", "target_species",
            "value", "measure")


def peptide_key(df: pd.DataFrame) -> pd.Series:
    seq = df["sequence"] if "sequence" in df.columns else None
    pid = df["peptide_id"] if "peptide_id" in df.columns else None
    if seq is None:
        return pid.astype(str)
    if pid is None:
        return seq.astype(str)
    return seq.fillna("").replace("", pd.NA).fillna(pid.astype(str)).astype(str)


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--parquet", type=Path, default=PARQUET)
    ap.add_argument("--show", type=int, default=25)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    if not args.parquet.exists():
        log.error("missing %s -- run scripts/audit_data.py first", args.parquet)
        return 1
    df = pd.read_parquet(args.parquet)
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        log.error("parquet lacks expected columns: %s", missing)
        log.error("columns present: %s", list(df.columns))
        return 1

    df = df.copy()
    df["pep"] = peptide_key(df)
    # Both axes come from DBAASP's structured fields. The free-text route was
    # the reason this query returned "0 salt series at fixed pH": parse_salt
    # read notes while the populated ionicStrength and saltType fields went
    # unread, and parse_ph read robustness annotations as assay conditions.
    df["has_salt"] = df["ionic_strength_M"].notna()
    df["discrete_ph"] = (df["ph_source"] == "structured") & df["ph"].notna()
    df["range_ph"] = df["ph_source"].isin(
        ["note_discrete", "note_range"]) & df["ph"].notna()

    log.info("=" * 78)
    log.info("RECORDS STATING BOTH pH AND IONIC STRENGTH")
    log.info("=" * 78)
    log.info("  records                      %d", len(df))
    log.info("  stating NaCl                 %d", int(df["has_salt"].sum()))
    log.info("  stating a structured pH      %d", int(df["discrete_ph"].sum()))
    both = df["has_salt"] & df["discrete_ph"]
    log.info("  stating BOTH                 %d   <-- the testable set",
             int(both.sum()))
    both_loose = df["has_salt"] & (df["discrete_ph"] | df["range_ph"])
    log.info("  BOTH, counting note pH       %d   (a note is not an assay "
             "condition; shown for contrast)", int(both_loose.sum()))

    sub = df[both]
    if sub.empty:
        log.info("")
        log.info("  EMPTY. The two axes never co-occur in a single record, so")
        log.info("  the ionic-strength claim cannot be tested against this")
        log.info("  corpus however large it is. That is itself a reportable")
        log.info("  finding, and a sharper one than a low percentage: the")
        log.info("  variables are not merely rare, they are never recorded")
        log.info("  together.")
        return 0

    log.info("  peptides involved            %d", sub["pep"].nunique())
    log.info("  organisms involved           %d", sub["target_species"].nunique())
    log.info("  ionic strength range         %.4f to %.4f M",
             float(sub["ionic_strength_M"].min()),
             float(sub["ionic_strength_M"].max()))
    log.info("  pH range                     %.2f to %.2f",
             float(sub["ph"].min()), float(sub["ph"].max()))

    # --- the three designs, in order of value ----------------------------
    g = sub.groupby(["pep", "target_species"])
    stats = g.agg(n=("value", "size"),
                  n_ph=("ph", "nunique"),
                  n_salt=("ionic_strength_M", "nunique")).reset_index()

    salt_series = stats[(stats["n_salt"] >= 2) & (stats["n_ph"] == 1)]
    ph_series = stats[(stats["n_ph"] >= 2) & (stats["n_salt"] == 1)]
    both_vary = stats[(stats["n_ph"] >= 2) & (stats["n_salt"] >= 2)]

    log.info("")
    log.info("=" * 78)
    log.info("WHAT CAN ACTUALLY BE TESTED")
    log.info("=" * 78)
    log.info("  peptide x organism pairs with:")
    log.info("    salt varying, pH FIXED     %d   <-- isolates ionic strength",
             len(salt_series))
    log.info("    pH varying, salt fixed     %d", len(ph_series))
    log.info("    both varying               %d   (confounded unless dense)",
             len(both_vary))

    if len(salt_series):
        log.info("")
        log.info("  A salt series at fixed pH is the direct test. Predicted")
        log.info("  undissociated acid is a function of ionic strength, so if")
        log.info("  the measured MIC tracks the corrected prediction better")
        log.info("  than the naive one across such a series, the central claim")
        log.info("  has experimental support rather than a simulation.")
        log.info("")
        log.info("  %-28s %-26s %5s %6s %6s", "peptide", "organism",
                 "n", "n_pH", "n_salt")
        log.info("  " + "-" * 74)
        for _, r in salt_series.sort_values("n", ascending=False).head(
                args.show).iterrows():
            log.info("  %-28s %-26s %5d %6d %6d", str(r["pep"])[:28],
                     str(r["target_species"])[:26], r["n"], r["n_ph"],
                     r["n_salt"])
    else:
        log.info("")
        log.info("  NO salt series at fixed pH. Ionic strength cannot be")
        log.info("  isolated here: wherever salt varies, pH varies too, so any")
        log.info("  apparent effect is confounded. Say this plainly rather")
        log.info("  than fitting the confounded set and hoping.")

    out = args.out or (REPO_ROOT / "reports" / "salt_ph_overlap.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "records": len(df),
        "stating_salt": int(df["has_salt"].sum()),
        "stating_discrete_ph": int(df["discrete_ph"].sum()),
        "stating_both": int(both.sum()),
        "pairs_salt_series_fixed_ph": len(salt_series),
        "pairs_ph_series_fixed_salt": len(ph_series),
        "pairs_both_vary": len(both_vary),
        "salt_series": salt_series.to_dict("records"),
        "ph_series": ph_series.head(200).to_dict("records"),
        "both_vary": both_vary.head(200).to_dict("records"),
    }, indent=2, default=str))
    sub.to_csv(REPO_ROOT / "reports" / "salt_ph_records.csv", index=False)
    log.info("")
    log.info("wrote %s", out)
    log.info("wrote %s", REPO_ROOT / "reports" / "salt_ph_records.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
