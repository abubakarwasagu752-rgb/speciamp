#!/usr/bin/env python3
"""Re-analyse the DBAASP pH coverage, counting ONLY explicitly stated pH.

READ-ONLY. Touches nothing in the repo; reads the records the audit already
wrote and recomputes the verdict.

Why this exists
---------------
The original audit counted a peptide as "measured at more than one pH" using
whatever pH value a record carried, including values INFERRED from the medium
name. That inference maps "MHB" to 7.3, "LB" to 7.0, "BHI" to 7.4 and so on.
It is a reasonable default for a single record, but it is not evidence of pH
variation: a peptide tested in MHB and again in LB has not been studied across
pH, it has been studied in two broths that happen to carry different nominal
labels. Counting that as pH variation inflates the headline number and, in this
corpus, flipped the verdict from INSUFFICIENT to MARGINAL.

This script recomputes the same statistics restricted to records that actually
state a pH, and reports both so the difference is visible.

    python reaudit.py
    python reaudit.py --records data/interim/dbaasp_records.csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def load(path: Path | None):
    import pandas as pd

    candidates = [path] if path else [
        Path("data/interim/dbaasp_records.parquet"),
        Path("data/interim/dbaasp_records.csv"),
    ]
    for p in candidates:
        if p and p.exists():
            df = pd.read_parquet(p) if p.suffix == ".parquet" else pd.read_csv(p)
            print(f"records: {p}  ({len(df)} rows)\n")
            return df
    sys.exit(
        "No records file found. Run from the repo root, or pass --records.\n"
        "Expected data/interim/dbaasp_records.{parquet,csv}"
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--records", type=Path, default=None)
    args = ap.parse_args()


    df = load(args.records)
    need = {"ph", "ph_source", "sequence"}
    missing = need - set(df.columns)
    if missing:
        sys.exit(f"records file lacks columns: {sorted(missing)}")

    key = df["sequence"].fillna("").astype(str)
    key = key.where(key.str.len() > 0, df.get("peptide_id", "").astype(str))

    explicit_mask = df["ph_source"].isin(["explicit", "range_midpoint"])
    inferred_mask = df["ph_source"] == "medium_inferred"

    def multi_count(mask):
        sub = df[mask & df["ph"].notna()]
        if sub.empty:
            return 0, {}
        g = sub.groupby(key[sub.index])["ph"].apply(lambda s: set(s.round(1)))
        multi = {k: v for k, v in g.items() if len(v) > 1}
        return len(multi), multi

    n_all, _ = multi_count(df["ph"].notna())
    n_exp, multi_exp = multi_count(explicit_mask)

    print("=" * 68)
    print("pH PROVENANCE")
    print("=" * 68)
    tot = len(df)
    print(f"  total records                  {tot}")
    print(f"  pH stated explicitly           {int(explicit_mask.sum())}"
          f"  ({100 * explicit_mask.sum() / max(tot, 1):.1f}%)")
    print(f"  pH inferred from medium name   {int(inferred_mask.sum())}"
          f"  ({100 * inferred_mask.sum() / max(tot, 1):.1f}%)")
    print(f"  no pH at all                   {int((df['ph_source'] == 'none').sum())}")

    print()
    print("=" * 68)
    print("PEPTIDES MEASURED AT MORE THAN ONE pH")
    print("=" * 68)
    print(f"  counting ALL pH values (original audit)      {n_all}")
    print(f"  counting ONLY explicitly stated pH           {n_exp}")
    print()
    if n_all > n_exp:
        print(f"  The difference of {n_all - n_exp} is medium-label variation, not pH data.")
        print("  A peptide tested in MHB (7.3) and LB (7.0) has not been studied")
        print("  across pH; it has been studied in two broths with different")
        print("  nominal labels. That cannot support a pH-dependence model.")

    if multi_exp:
        print("\n  Peptides with genuine multi-pH measurements:")
        for seq, phs in list(multi_exp.items())[:10]:
            label = (seq[:28] + "...") if len(str(seq)) > 31 else seq
            print(f"    {label:<34} pH {sorted(phs)}")

    exp_ph = df.loc[explicit_mask, "ph"].dropna()
    if len(exp_ph):
        print()
        print("=" * 68)
        print("DISTRIBUTION OF EXPLICITLY STATED pH")
        print("=" * 68)
        print(f"  n={len(exp_ph)}  min={exp_ph.min():.2f}  max={exp_ph.max():.2f}"
              f"  median={exp_ph.median():.2f}")
        vc = exp_ph.round(1).value_counts().sort_index()
        for ph, n in vc.items():
            print(f"    pH {ph:<5} {'#' * min(int(n), 50)} {n}")
        spread = float(exp_ph.quantile(0.75) - exp_ph.quantile(0.25)) if len(exp_ph) >= 4 else 0.0
        print(f"  interquartile spread: {spread:.2f} pH units")
    else:
        spread = 0.0

    salt_col = "nacl_M" if "nacl_M" in df.columns else None
    n_salt = int(df[salt_col].notna().sum()) if salt_col else 0

    print()
    print("=" * 68)
    print("CORRECTED VERDICT")
    print("=" * 68)

    n_exp_records = int(explicit_mask.sum())
    MIN_RECORDS = 30

    def insufficient_detail() -> None:
        print(f"  Ionic strength is worse: {n_salt} of {tot} records state salt,")
        print("  so the activity correction has no measured I to work from here.")
        print()
        print("  This is a finding, not a failure. 'Public AMP databases do not")
        print("  record the experimental conditions needed to model pH or ionic")
        print("  strength dependence' is reportable, and it is the strongest")
        print("  available justification for the mechanistic framing.")
        print()
        print("  What this corpus CAN support:")
        print("    - a peptide-only baseline: sequence descriptors -> MIC")
        print("    - grouped by peptide cluster and organism")
        print("    - with NO pH or speciation claim attached")
        print()
        print("  What it cannot support, and must not be used for:")
        print("    - any ablation involving acid or speciation features")
        print("    - any claim about pH dependence of activity")

    if n_exp_records < MIN_RECORDS:
        # An interquartile spread from a handful of records is not a statistic.
        # The original audit could return MARGINAL on the strength of a wide
        # spread across 12 points; that is noise with a decimal point on it.
        print("  INSUFFICIENT.")
        print()
        print(f"  Only {n_exp_records} records state a pH at all (of {tot}), below the")
        print(f"  {MIN_RECORDS} needed before a spread means anything. Any interquartile")
        print("  range computed from them is noise, and a verdict resting on it")
        print("  would be too.")
        print()
        insufficient_detail()
    elif n_exp >= 30 and spread >= 0.8:
        print("  USABLE.")
        print()
        print(f"  {n_exp} peptides vary across explicitly stated pH with an")
        print(f"  interquartile spread of {spread:.2f} units. A supervised model can")
        print("  learn genuine pH dependence here.")
    elif n_exp >= 10 or spread >= 0.5:
        print("  MARGINAL.")
        print()
        print(f"  {n_exp} peptides vary across explicitly stated pH, spread {spread:.2f}.")
        print("  Constrain the pH response to the mechanistic terms and let ML")
        print("  fit only the residual.")
    else:
        print("  INSUFFICIENT.")
        print()
        print(f"  Only {n_exp} peptide(s) have measurements at more than one")
        print(f"  explicitly stated pH, and only {n_exp_records} of {tot} records state a")
        print("  pH at all. A supervised model CANNOT learn pH dependence from")
        print("  this corpus; it would learn peptide identity and report a")
        print("  misleadingly good cross-validation score.")
        print()
        insufficient_detail()

    print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
