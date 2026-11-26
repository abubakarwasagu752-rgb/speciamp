#!/usr/bin/env python3
"""Build the feature matrix from audited activity records.

Runs after scripts/audit_data.py. Reads the flattened DBAASP records, keeps
only rows usable for modelling, attaches speciation and peptide features, and
writes a modelling-ready table plus a provenance manifest.

Rows are dropped, never silently repaired. Every exclusion is counted and
reported, because the exclusion table belongs in the manuscript's methods
section and a reviewer will ask for it.

Usage
-----
    python scripts/build_features.py --n-jobs 16
    python scripts/build_features.py --acid lactic --require-explicit-ph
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

from speciamp.data.dbaasp import to_mg_per_L  # noqa: E402
from speciamp.features import Condition, feature_provenance, featurise  # noqa: E402
from speciamp.peptide.library import PEPTIDES  # noqa: E402

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s %(levelname)-7s %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger("features")


def _load_records(interim: Path) -> pd.DataFrame:
    for name in ["dbaasp_records.parquet", "dbaasp_records.csv"]:
        p = interim / name
        if p.exists():
            log.info("reading %s", p)
            return pd.read_parquet(p) if p.suffix == ".parquet" else pd.read_csv(p)
    raise FileNotFoundError(
        f"No activity records in {interim}. Run scripts/audit_data.py first."
    )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-jobs", type=int, default=1)
    ap.add_argument("--acid", default=None,
                    help="acid assumed present in the assay medium (default: none)")
    ap.add_argument("--acid-M", type=float, default=0.0,
                    help="total acid concentration, mol/L")
    ap.add_argument("--require-explicit-ph", action="store_true",
                    help="drop rows whose pH was inferred from the medium name")
    ap.add_argument("--measures", default="MIC",
                    help="comma-separated activity measures to keep")
    ap.add_argument("--data-root", default=None)
    args = ap.parse_args()

    root = Path(args.data_root or os.environ.get("SPECIAMP_DATA", REPO_ROOT))
    interim = root / "data" / "interim"
    processed = root / "data" / "processed"
    processed.mkdir(parents=True, exist_ok=True)

    df = _load_records(interim)
    n0 = len(df)
    exclusions: list[tuple[str, int]] = []

    def drop(mask: pd.Series, reason: str) -> None:
        nonlocal df
        n = int(mask.sum())
        if n:
            exclusions.append((reason, n))
            df = df[~mask].copy()

    # --- filtering -------------------------------------------------------
    keep = {m.strip().upper() for m in args.measures.split(",")}
    drop(~df["measure"].astype(str).str.upper().isin(keep),
         f"activity measure not in {sorted(keep)}")
    drop(df["value"].isna() | (df["value"] <= 0), "missing or non-positive value")
    drop(df["sequence"].isna() | (df["sequence"].astype(str).str.len() < 5),
         "sequence missing or shorter than 5 residues")
    drop(df["ph"].isna(), "no pH information")
    if args.require_explicit_ph:
        drop(~df["ph_source"].isin(["explicit", "range_midpoint"]),
             "pH inferred from medium name, not stated")
    drop(df["target_group"] == "unknown", "target organism not classifiable")

    if df.empty:
        log.error("every row was excluded; nothing to featurise")
        for reason, n in exclusions:
            log.error("  %-50s %d", reason, n)
        return 1

    # --- target ----------------------------------------------------------
    # Normalise to mg/L, then log10. Rows whose units cannot be converted
    # without a molecular weight are dropped rather than guessed.
    mw_lookup = {p.sequence: p.molecular_weight()
                 for p in PEPTIDES.values() if p.sequence}

    def _mw(seq: str) -> float | None:
        if seq in mw_lookup:
            return mw_lookup[seq]
        try:
            from speciamp.peptide.ionization import Peptide
            return Peptide(name="x", sequence=str(seq)).molecular_weight()
        except Exception:  # noqa: BLE001
            return None

    converted = [
        to_mg_per_L(float(v), str(u), _mw(str(s)))
        for v, u, s in zip(df["value"], df["unit"], df["sequence"], strict=True)
    ]
    df["mic_mg_L"] = converted
    drop(df["mic_mg_L"].isna() | (df["mic_mg_L"] <= 0),
         "concentration unit not convertible to mg/L")

    # Sequences carrying X or any other non-standard letter cannot be turned
    # into a Peptide, which refuses them so that modifications are declared
    # rather than guessed. _mw already fails closed on them, but a record in
    # mass units never needs a molecular weight, so those rows survive the
    # conversion filter and reach the featuriser, where Peptide() raises.
    # Exclude them here so they are counted like every other exclusion.
    from speciamp.peptide.ionization import STANDARD_AA
    _std = set(STANDARD_AA)
    drop(df["sequence"].map(lambda s: bool(set(str(s)) - _std)),
         "sequence contains non-standard residue letters")

    if df.empty:
        log.error("no rows survived unit conversion")
        return 1
    df["log10_mic_mg_L"] = np.log10(df["mic_mg_L"].astype(float))

    log.info("retained %d of %d records", len(df), n0)
    for reason, n in exclusions:
        log.info("  excluded %-50s %d", reason, n)

    # --- featurise -------------------------------------------------------
    conds = [
        Condition(
            peptide=str(r.sequence), pH=float(r.ph),
            acid=args.acid, acid_total_M=args.acid_M,
            nacl_M=float(r.nacl_M) if pd.notna(r.nacl_M) else 0.0,
            target_group=str(r.target_group),
        )
        for r in df.itertuples()
    ]
    log.info("featurising %d conditions on %d workers", len(conds), args.n_jobs)
    feats = featurise(conds, n_jobs=args.n_jobs, warn_unverified=True)

    meta_cols = ["peptide_name", "sequence", "target_species", "target_group",
                 "ph", "ph_source", "medium", "reference",
                 "mic_mg_L", "log10_mic_mg_L"]
    meta = df[[c for c in meta_cols if c in df.columns]].reset_index(drop=True)
    out = pd.concat([meta, feats.drop(columns=["peptide"], errors="ignore")], axis=1)

    path = processed / "features.parquet"
    try:
        out.to_parquet(path, index=False)
    except Exception:  # noqa: BLE001
        path = processed / "features.csv"
        out.to_csv(path, index=False)
    log.info("wrote %s  shape=%s", path, out.shape)

    manifest = {
        "n_input_records": n0,
        "n_retained": len(out),
        "exclusions": [{"reason": r, "n": n} for r, n in exclusions],
        "acid_assumed": args.acid,
        "acid_total_M": args.acid_M,
        "require_explicit_ph": args.require_explicit_ph,
        "measures_kept": sorted(keep),
        "n_unique_sequences": int(out["sequence"].nunique())
        if "sequence" in out else None,
        "n_unique_organisms": int(out["target_species"].nunique())
        if "target_species" in out else None,
        "ph_min": float(out["ph"].min()) if "ph" in out else None,
        "ph_max": float(out["ph"].max()) if "ph" in out else None,
    }
    (processed / "features_manifest.json").write_text(json.dumps(manifest, indent=2))
    feature_provenance().to_csv(processed / "feature_provenance.csv", index=False)

    print("\n" + json.dumps(manifest, indent=2))
    if manifest["ph_max"] is not None:
        spread = manifest["ph_max"] - manifest["ph_min"]
        if spread < 0.5:
            print(f"\nWARNING: pH spans only {spread:.2f} units in the retained "
                  "data. A supervised pH model fitted here would be "
                  "uninterpretable. Use the mechanistic model instead.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
