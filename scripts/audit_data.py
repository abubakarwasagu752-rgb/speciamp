#!/usr/bin/env python3
"""Audit how much usable pH variation the AMP databases actually contain.

RUN THIS ON THE CLUSTER FIRST, BEFORE ANY MODELLING.

This is the gate on the whole project. The hypothesis under test is that
peptide activity depends on pH through acid speciation and peptide charge. That
hypothesis can only be *fitted* if the training corpus contains peptides
measured at more than one pH. Most AMP MIC data is collected in standardised
broth near pH 7.2-7.4, so there is a real chance the corpus has no pH variance
at all.

If that turns out to be the case it is not a failure -- it is a finding, and it
redirects the project from "fit a pH model" to "derive a mechanistic pH model
and validate it against the sparse pH-resolved literature". Either way the
decision is made on measured evidence rather than assumption.

Outputs
-------
data/interim/dbaasp_records.parquet   all flattened activity records
data/interim/coverage_report.json     machine-readable audit
reports/coverage_audit.txt            human-readable verdict
reports/ph_coverage.png               distribution figure

Usage
-----
    python scripts/audit_data.py                  # full pull (slow, cached)
    python scripts/audit_data.py --limit 2000     # quick look
    python scripts/audit_data.py --no-cache       # force refetch
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import traceback
from dataclasses import asdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from speciamp.data.dbaasp import (  # noqa: E402
    DBAASPClient,
    audit_ph_coverage,
    extract_activities,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)-7s %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("audit")


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--limit", type=int, default=None,
                    help="stop after N peptide records (for a quick look)")
    ap.add_argument("--no-cache", action="store_true",
                    help="bypass the local response cache")
    ap.add_argument("--cache-dir", default=None,
                    help="cache location; defaults to $SPECIAMP_DATA or data/raw")
    ap.add_argument("--out-dir", default=None,
                    help="output root; defaults to $SPECIAMP_DATA or the repo")
    args = ap.parse_args()

    import os

    data_root = Path(args.out_dir or os.environ.get("SPECIAMP_DATA", REPO_ROOT))
    cache_dir = Path(args.cache_dir
                     or (data_root / "data" / "raw" / "dbaasp_cache"))
    interim = data_root / "data" / "interim"
    reports = data_root / "reports"
    for d in (cache_dir, interim, reports):
        d.mkdir(parents=True, exist_ok=True)

    log.info("cache:   %s", cache_dir)
    log.info("outputs: %s", data_root)

    client = DBAASPClient(cache_dir=cache_dir, use_cache=not args.no_cache)

    log.info("fetching DBAASP peptide records...")
    records = []
    n_peptides = 0
    try:
        for pep in client.iter_peptides(limit=args.limit):
            n_peptides += 1
            records.extend(extract_activities(pep))
            if n_peptides % 500 == 0:
                log.info("  %d peptides -> %d activity records",
                         n_peptides, len(records))
    except Exception as exc:  # noqa: BLE001
        log.error("fetch failed: %s", exc)
        log.error("traceback:\n%s", traceback.format_exc())
        if not records:
            log.error(
                "No records retrieved at all. Check that the cluster has "
                "outbound HTTPS to dbaasp.org, and that the API schema has not "
                "changed (see DBAASPClient.iter_peptides)."
            )
            return 1
        log.warning("continuing with the %d records retrieved so far", len(records))

    log.info("retrieved %d activity records from %d peptides",
             len(records), n_peptides)

    report = audit_ph_coverage(records)
    text = report.summary()
    print("\n" + text + "\n")

    (reports / "coverage_audit.txt").write_text(text + "\n")
    (interim / "coverage_report.json").write_text(
        json.dumps(asdict(report), indent=2, default=str)
    )

    # Persist the flattened records for the feature pipeline
    try:
        import pandas as pd

        df = pd.DataFrame([
            {k: v for k, v in asdict(r).items() if k != "raw"} for r in records
        ])
        path = interim / "dbaasp_records.parquet"
        try:
            df.to_parquet(path, index=False)
        except Exception:  # pyarrow missing
            path = interim / "dbaasp_records.csv"
            df.to_csv(path, index=False)
        log.info("wrote %s (%d rows)", path, len(df))

        _plot(df, reports / "ph_coverage.png")
    except ImportError:
        log.warning("pandas unavailable; skipped tabular export")

    log.info("audit complete. Read reports/coverage_audit.txt before modelling.")
    return 0


def _plot(df, path: Path) -> None:
    """Distribution of assay pH, split by whether it was stated or inferred."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))

    explicit = df[df["ph_source"].isin(["explicit", "range_midpoint"])]["ph"].dropna()
    inferred = df[df["ph_source"] == "medium_inferred"]["ph"].dropna()

    ax = axes[0]
    bins = [x / 10 for x in range(20, 101, 2)]
    if len(inferred):
        ax.hist(inferred, bins=bins, alpha=0.6, label=f"inferred (n={len(inferred)})")
    if len(explicit):
        ax.hist(explicit, bins=bins, alpha=0.85, label=f"explicit (n={len(explicit)})")
    ax.set_xlabel("assay pH")
    ax.set_ylabel("records")
    ax.set_title("Where the measurements actually sit")
    ax.legend(frameon=False)

    ax = axes[1]
    counts = df["ph_source"].value_counts()
    ax.barh(counts.index.astype(str), counts.values)
    ax.set_xlabel("records")
    ax.set_title("Provenance of the pH value")

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    raise SystemExit(main())
