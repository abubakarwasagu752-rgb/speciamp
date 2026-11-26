#!/usr/bin/env python3
"""Verify every library peptide sequence against UniProt. RUN THIS ON THE CLUSTER.

Why this script exists
----------------------
The peptide sequences in ``speciamp.peptide.library`` were transcribed from the
literature by hand. A single wrong residue silently corrupts every downstream
charge, descriptor and model coefficient, and the error would be invisible in
the results. This script fetches the authoritative sequence from UniProt and
compares it, residue by residue, to what the library claims.

It is kept out of the test suite on purpose: it needs network access, and tests
must stay hermetic. Run it once after cloning, and again whenever the library
changes.

Usage
-----
    python scripts/verify_sequences.py                 # verify and report
    python scripts/verify_sequences.py --write-status  # persist results to JSON
    python scripts/verify_sequences.py --strict        # exit 1 on any mismatch

Notes on mature vs precursor sequences
--------------------------------------
UniProt entries for bacteriocins usually hold the *precursor*, including the
leader peptide that is cleaved during maturation. The library stores the
*mature* peptide. The script therefore accepts a match if the library sequence
appears as a contiguous substring of the UniProt sequence, and reports the
offset so the leader length can be sanity-checked by eye. An exact full-length
match is reported separately as the strongest result.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from speciamp.peptide.library import PEPTIDES  # noqa: E402

UNIPROT_FASTA = "https://rest.uniprot.org/uniprotkb/{acc}.fasta"
TIMEOUT = 30
RETRIES = 3
BACKOFF = 2.0


@dataclass
class VerificationRecord:
    name: str
    uniprot: str | None
    status: str  # exact | substring | mismatch | no_accession | fetch_failed | skipped
    library_length: int
    uniprot_length: int | None = None
    offset: int | None = None
    detail: str = ""


def fetch_fasta(accession: str) -> str | None:
    """Fetch a UniProt sequence, retrying transient failures."""
    import requests

    url = UNIPROT_FASTA.format(acc=accession)
    for attempt in range(1, RETRIES + 1):
        try:
            resp = requests.get(url, timeout=TIMEOUT)
            if resp.status_code == 200:
                lines = resp.text.strip().splitlines()
                return "".join(ln.strip() for ln in lines
                               if not ln.startswith(">"))
            if resp.status_code == 404:
                return None
            print(f"  HTTP {resp.status_code} for {accession} "
                  f"(attempt {attempt}/{RETRIES})", file=sys.stderr)
        except Exception as exc:  # noqa: BLE001
            print(f"  fetch error for {accession}: {exc} "
                  f"(attempt {attempt}/{RETRIES})", file=sys.stderr)
        if attempt < RETRIES:
            time.sleep(BACKOFF * attempt)
    return None


def best_window_identity(lib: str, up: str) -> float:
    """Highest fractional identity of ``lib`` against any window of ``up``.

    Used to separate a genuinely wrong sequence (high local identity, a few
    differing residues) from a wrong accession (no meaningful similarity
    anywhere in the entry).
    """
    if not lib or not up or len(lib) > len(up):
        return 0.0
    best = 0
    for off in range(len(up) - len(lib) + 1):
        matches = sum(1 for x, y in zip(lib, up[off:], strict=False) if x == y)
        best = max(best, matches)
    return best / len(lib)


def first_difference(a: str, b: str) -> str:
    """Human-readable description of where two sequences first diverge."""
    for i, (x, y) in enumerate(zip(a, b, strict=False)):
        if x != y:
            lo = max(0, i - 5)
            return (f"first difference at position {i + 1}: "
                    f"library {x!r} vs uniprot {y!r} "
                    f"(...{a[lo:i + 6]} vs ...{b[lo:i + 6]})")
    if len(a) != len(b):
        return f"length differs: library {len(a)} vs uniprot {len(b)}"
    return "identical"


def verify_one(name: str, pep) -> VerificationRecord:
    if not pep.sequence:
        return VerificationRecord(
            name, pep.uniprot, "skipped", 0,
            detail="declared-group polymer, no sequence to verify",
        )
    if not pep.uniprot:
        return VerificationRecord(
            name, None, "no_accession", len(pep.sequence),
            detail="no UniProt accession recorded; verify manually against "
                   f"the cited source: {pep.source}",
        )

    up = fetch_fasta(pep.uniprot)
    if up is None:
        return VerificationRecord(
            name, pep.uniprot, "fetch_failed", len(pep.sequence),
            detail="could not retrieve sequence from UniProt",
        )

    lib = pep.sequence
    if lib == up:
        return VerificationRecord(name, pep.uniprot, "exact", len(lib), len(up), 0,
                                  "exact full-length match")
    idx = up.find(lib)
    if idx >= 0:
        return VerificationRecord(
            name, pep.uniprot, "substring", len(lib), len(up), idx,
            f"mature peptide found at offset {idx} "
            f"(leader of {idx} residues cleaved)",
        )
    # Before declaring the sequence wrong, ask whether the ACCESSION is wrong.
    # A library sequence that shares no appreciable window with the entry is
    # almost certainly being compared against a different protein.
    best = best_window_identity(lib, up)
    if best < 0.4:
        return VerificationRecord(
            name, pep.uniprot, "wrong_accession", len(lib), len(up), None,
            f"best local identity only {best:.0%}; this accession looks like a "
            f"different protein (entry starts {up[:6]}, library starts "
            f"{lib[:6]}). Check the accession before touching the sequence.",
        )
    return VerificationRecord(
        name, pep.uniprot, "mismatch", len(lib), len(up), None,
        f"best local identity {best:.0%}; " + first_difference(lib, up),
    )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--write-status", action="store_true",
                    help="write results to data/external/sequence_verification.json")
    ap.add_argument("--strict", action="store_true",
                    help="exit non-zero if any sequence fails to verify")
    ap.add_argument("--only", nargs="*", help="verify only these peptide names")
    args = ap.parse_args()

    names = args.only or sorted(PEPTIDES)
    records: list[VerificationRecord] = []

    print(f"Verifying {len(names)} peptide sequences against UniProt\n")
    for name in names:
        pep = PEPTIDES[name]
        print(f"- {name} ({pep.uniprot or 'no accession'})")
        rec = verify_one(name, pep)
        records.append(rec)
        print(f"    {rec.status.upper()}: {rec.detail}")

    counts: dict[str, int] = {}
    for r in records:
        counts[r.status] = counts.get(r.status, 0) + 1

    print("\n" + "=" * 70)
    print("SUMMARY")
    for status in ["exact", "substring", "mismatch", "wrong_accession",
                   "no_accession", "fetch_failed", "skipped"]:
        if status in counts:
            print(f"  {status:<14} {counts[status]}")

    problems = [r for r in records if r.status == "mismatch"]
    bad_acc = [r for r in records if r.status == "wrong_accession"]
    manual = [r for r in records if r.status in ("no_accession", "skipped")]

    if problems:
        print("\nMISMATCHES -- these sequences are WRONG and must be corrected")
        print("in src/speciamp/peptide/library.py before any result is trusted:")
        for r in problems:
            print(f"  {r.name}: {r.detail}")
    if bad_acc:
        print("\nWRONG ACCESSION -- the sequence may well be fine; the accession")
        print("points at a different protein. Fix the accession, then re-run:")
        for r in bad_acc:
            print(f"  {r.name}: {r.detail}")
    if manual:
        print("\nNeeds manual verification against the cited primary source:")
        for r in manual:
            print(f"  {r.name}: {r.detail}")

    if args.write_status:
        out = REPO_ROOT / "data" / "external" / "sequence_verification.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps([asdict(r) for r in records], indent=2))
        print(f"\nWrote {out.relative_to(REPO_ROOT)}")
        print("Set sequence_verified=True in library.py only for entries "
              "reported as 'exact' or 'substring'.")

    if args.strict and (problems or bad_acc or
                        any(r.status == "fetch_failed" for r in records)):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
