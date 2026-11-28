#!/usr/bin/env python3
"""Show the text every explicit pH was parsed from, and judge whether it is real.

Why this exists
---------------
The coverage audit flipped from INSUFFICIENT to USABLE after the corpus grew
and after a change to field flattening (coerce_text) let pH be recovered from
object-valued notes. That change is a plausible cause of the flip, not just a
bystander, because parse_ph matches "pH <number>" ANYWHERE in free text with
no notion of context. These are indistinguishable to it:

    "MIC determined at pH 5.5"                         <- a real assay pH
    "washed twice with 0.1 M potassium phosphate       <- a purification step
     buffer pH 7"                                         pH, not an assay

The second sentence is real: it appears verbatim in Naimi 2022, describing
reuterin production. If notes of that kind are common in DBAASP, the explicit
pH count is inflated and the USABLE verdict is an artefact of this project's
own code rather than a property of the database.

This script does not decide anything. It prints the evidence so a human can.
Nothing downstream should be rebuilt until the sampled text has been read.

Usage
-----
    python scripts/audit_ph_provenance.py
    python scripts/audit_ph_provenance.py --show 60
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from speciamp.data.dbaasp import (  # noqa: E402
    DBAASPClient,
    activity_notes,
    extract_activities,
)

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger("provenance")

# Words that, appearing near the pH, suggest the number describes sample
# preparation rather than the antimicrobial assay. Deliberately broad: the
# point is to surface candidates for reading, not to auto-classify.
PREP_HINTS = (
    "buffer", "wash", "washed", "elut", "purif", "dialy", "resuspend",
    "suspend", "chromatograph", "hplc", "lyophil", "extract", "stock",
    "dissolv", "adjusted to ph", "equilibrat", "column", "supernatant",
    "centrifug", "storage", "stored",
)
ASSAY_HINTS = (
    "mic", "assay", "incubat", "broth", "medium", "media", "growth",
    "inhibit", "tested at", "measured at", "determined at", "performed at",
    "culture", "inocul",
)


def _notes(rec) -> str:
    """The exact text parse_ph saw, rebuilt from the stored raw payload.

    ActivityRecord does not keep the assembled notes string, so this goes
    back to the raw payload through the same function extract_activities
    uses. Reconstructing it any other way would risk auditing text the
    parser never actually saw.
    """
    return activity_notes(rec.raw or {})


def window(text: str, ph: float, span: int = 90) -> str:
    """The text around the matched pH, for reading."""
    m = re.search(rf"pH\s*[:=]?\s*{re.escape(f'{ph:g}')}", text, re.I)
    if not m:
        m = re.search(r"pH", text, re.I)
    if not m:
        return text[:span * 2].replace("\n", " ")
    lo = max(0, m.start() - span)
    return ("..." if lo else "") + text[lo:m.end() + span].replace("\n", " ")


def classify(text: str) -> str:
    t = text.lower()
    prep = any(h in t for h in PREP_HINTS)
    assay = any(h in t for h in ASSAY_HINTS)
    if prep and not assay:
        return "LOOKS LIKE PREP"
    if assay and not prep:
        return "looks like assay"
    if prep and assay:
        return "AMBIGUOUS"
    return "no context words"


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--show", type=int, default=40,
                    help="how many sampled records to print (default 40)")
    ap.add_argument("--extreme", action="store_true",
                    help="show records whose pH is outside the range any "
                         "organism grows in. A MIC assay does not happen at "
                         "pH 2 or pH 12, so such a value is almost certainly "
                         "a stability or storage range that parse_ph read as "
                         "an assay condition. These sit at both ends of the "
                         "x-axis and carry disproportionate leverage in any "
                         "speciation fit, so they are worth reading one by "
                         "one before training on them.")
    ap.add_argument("--extreme-low", type=float, default=2.5)
    ap.add_argument("--extreme-high", type=float, default=10.0)
    ap.add_argument("--cache", type=Path,
                    default=REPO_ROOT / "data" / "raw" / "dbaasp_cache")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    client = DBAASPClient(cache_dir=args.cache)
    log.info("replaying cache at %s", args.cache)
    log.info("every request is cached after a completed audit, so this is")
    log.info("disk-speed and makes no network calls")

    explicit = []
    n_pep = n_rec = 0
    for pep in client.iter_peptides():
        n_pep += 1
        for r in extract_activities(pep):
            n_rec += 1
            if r.ph is not None and r.ph_source in ("explicit", "range_midpoint"):
                explicit.append(r)

    log.info("")
    log.info("=" * 78)
    log.info("PROVENANCE OF EVERY EXPLICIT pH")
    log.info("=" * 78)
    log.info("  peptides scanned       %d", n_pep)
    log.info("  activity records       %d", n_rec)
    log.info("  records w/ explicit pH %d", len(explicit))

    if not explicit:
        log.info("  Nothing to inspect.")
        return 0

    # Which peptides carry more than one DISTINCT explicit pH? Those are the
    # ones that create the pH axis and drive the verdict, so they matter most.
    by_pep: dict[str, set[float]] = {}
    for r in explicit:
        by_pep.setdefault(r.sequence or r.peptide_id, set()).add(round(r.ph, 1))
    multi = {k: v for k, v in by_pep.items() if len(v) > 1}
    log.info("  peptides at >1 explicit pH %d   <-- this drives the verdict",
             len(multi))

    buckets = Counter(classify(_notes(r)) for r in explicit)
    log.info("")
    log.info("  Context around the matched pH, across all explicit records:")
    for k, v in buckets.most_common():
        log.info("    %-20s %5d  (%4.1f%%)", k, v, 100.0 * v / len(explicit))
    log.info("")
    log.info("  These labels are keyword heuristics, NOT a verdict. Read the")
    log.info("  samples below before trusting any of them.")

    # Sample from the multi-pH peptides first: they are what flipped the audit.
    multi_recs = [r for r in explicit
                  if (r.sequence or r.peptide_id) in multi]
    log.info("")
    log.info("=" * 78)
    log.info("SAMPLES FROM PEPTIDES AT >1 EXPLICIT pH")
    log.info("=" * 78)
    log.info("  If these read like purification steps rather than assay")
    log.info("  conditions, the USABLE verdict is an artefact and the pH axis")
    log.info("  is not real.")
    log.info("")
    for r in multi_recs[:args.show]:
        log.info("  [%s] pH %.2f  (%s)", r.peptide_id, r.ph, r.ph_source)
        log.info("      %s", classify(_notes(r)))
        log.info("      %s", window(_notes(r), r.ph))
        log.info("")

    if args.extreme:
        ext = [r for r in explicit
               if r.ph is not None
               and (r.ph <= args.extreme_low or r.ph >= args.extreme_high)]
        log.info("")
        log.info("=" * 78)
        log.info("EXTREME pH RECORDS (<= %.1f or >= %.1f)",
                 args.extreme_low, args.extreme_high)
        log.info("=" * 78)
        log.info("  %d of %d explicit records (%.1f%%)",
                 len(ext), len(explicit),
                 100.0 * len(ext) / max(len(explicit), 1))
        log.info("  No MIC assay runs at these pH values; the organisms do not")
        log.info("  grow there. Each line below should be read as: is this an")
        log.info("  assay condition, or a stability/storage range that")
        log.info("  parse_ph mistook for one?")
        log.info("")
        for r in sorted(ext, key=lambda x: x.ph)[:args.show]:
            log.info("  [%s] pH %.2f  (%s)  %s", r.peptide_id, r.ph,
                     r.ph_source, str(r.target_species)[:34])
            log.info("      %s", window(_notes(r), r.ph))
            log.info("")

    out = args.out or (REPO_ROOT / "reports" / "ph_provenance.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "peptides_scanned": n_pep, "records": n_rec,
        "explicit_records": len(explicit),
        "peptides_multi_explicit_ph": len(multi),
        "context_buckets": dict(buckets),
        "samples": [
            {"peptide_id": r.peptide_id, "ph": r.ph, "ph_source": r.ph_source,
             "classification": classify(_notes(r)),
             "context": window(_notes(r), r.ph),
             "medium": r.medium, "target": r.target_species}
            for r in multi_recs[:500]
        ],
    }, indent=2, default=str))
    log.info("wrote %s", out)
    log.info("")
    log.info("  DO NOT rebuild features or retrain until these have been read.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
