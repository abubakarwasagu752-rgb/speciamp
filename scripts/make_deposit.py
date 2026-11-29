#!/usr/bin/env python3
"""Assemble the Zenodo deposit, and leave DBAASP's records out of it.

A deposit exists so that someone else can get the same numbers. That does not
require shipping every byte the analysis read, and for the DBAASP pull it is
better that it does not.

DBAASP's published data access policy says its data is public domain and may
be freely distributed and copied, provided DBAASP receives a public
acknowledgement. Its terms-and-conditions document also carries a clause
headed "Non-Distribution of Data". Those two statements sit awkwardly
together, and this project is not the right place to decide which governs.

So the deposit ships the code that pulls the records, the audit that describes
them, and a manifest of counts and checksums that pins exactly which snapshot
was used -- but not the records. That is reproducible under either reading of
the terms, it keeps the archive small, and it is honest about the fact that an
outside database changes under us: a re-pull that no longer matches the
manifest is a finding, not a failure of the deposit.

What IS included, because it is ours or cannot be regenerated:

  data/external/measured_pka.csv          transcribed by hand from a
                                          reference table; 21 ionization
                                          steps, cited in the manuscript
  data/external/checkerboard_literature   curated from primary papers
  data/external/sequence_verification     a frozen snapshot that later
                                          queries are not guaranteed to
                                          reproduce
  reports/                                every derived number, each naming
                                          the file it came from
  src/, scripts/, tests/                  the code

Usage
-----
    python scripts/make_deposit.py --out dist/
    python scripts/make_deposit.py --out dist/ --check   # verify a manifest
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import subprocess
import sys
import tarfile
from datetime import UTC, datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger("deposit")

# Directories shipped whole.
INCLUDE_TREES = ("src", "scripts", "tests")

# Individual files shipped from the repository root.
INCLUDE_FILES = (
    "README.md", "LICENSE", "pyproject.toml", ".zenodo.json", ".gitignore",
)

# data/external is shipped except for anything matching these, and reports
# are shipped whole. data/raw, interim and processed are regenerated, and
# data/raw holds the DBAASP cache, which is deliberately not shipped.
# Directory names dropped wherever they appear, and file suffixes dropped.
EXCLUDE_DIRS = frozenset({"__pycache__", ".ipynb_checkpoints", ".pytest_cache"})
EXCLUDE_SUFFIXES = frozenset({".pyc", ".pyo"})
EXCLUDE_NAMES = frozenset({".DS_Store", "Thumbs.db"})

DBAASP_CACHE = Path("data/raw/dbaasp_cache")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def excluded(rel: Path) -> bool:
    """Whether a repository-relative path is left out of the deposit."""
    if EXCLUDE_DIRS.intersection(rel.parts[:-1]):
        return True
    return rel.suffix in EXCLUDE_SUFFIXES or rel.name in EXCLUDE_NAMES


def collect(root: Path) -> list[Path]:
    """Paths to ship, relative to the repository root."""
    out: list[Path] = []
    for tree in INCLUDE_TREES:
        for p in sorted((root / tree).rglob("*")):
            if p.is_file():
                rel = p.relative_to(root)
                if not excluded(rel):
                    out.append(rel)
    for name in INCLUDE_FILES:
        if (root / name).is_file():
            out.append(Path(name))
    # figures and tables are the manuscript's own outputs. They are kept out
    # of git history because the rasterisations are large and regenerable,
    # but a deposit is an archive rather than a history: a reader should get
    # the submission-ready files without having to rebuild them.
    for sub in ("data/external", "reports", "figures", "tables"):
        d = root / sub
        if not d.is_dir():
            continue
        for p in sorted(d.rglob("*")):
            if p.is_file():
                rel = p.relative_to(root)
                if not excluded(rel):
                    out.append(rel)
    return sorted(set(out))


def cache_fingerprint(root: Path) -> dict:
    """Describe the DBAASP snapshot WITHOUT shipping it.

    A re-pull is checked against this. Counts and a digest over the sorted
    per-file digests pin the snapshot without reproducing a single record.
    """
    cache = root / DBAASP_CACHE
    if not cache.is_dir():
        return {"present": False,
                "note": "no local DBAASP cache; re-pull with "
                        "scripts/fetch_dbaasp.py"}
    files = sorted(p for p in cache.rglob("*.json") if p.is_file())
    digests = [sha256(p) for p in files]
    roll = hashlib.sha256("".join(sorted(digests)).encode()).hexdigest()
    return {
        "present": True,
        "n_files": len(files),
        "total_bytes": sum(p.stat().st_size for p in files),
        "rollup_sha256": roll,
        "note": ("DBAASP records are intentionally NOT included. Re-pull and "
                 "compare rollup_sha256; a mismatch means the database has "
                 "changed since this analysis, which is expected over time."),
    }


PLACEHOLDER = "FILL IN"

# Placeholder names are detected by SHAPE, not by a list of known strings.
# A blocklist loses this race: 'Family, Given' was added after it had been
# pasted, and 'YOUR_FAMILY_NAME, YOUR_GIVEN_NAME' went straight through the
# next attempt. Whatever wording an instruction happens to use next is not
# predictable, so the test is on the form such text takes, not its content.
EXAMPLE_NAMES = frozenset({
    "family, given", "given family", "family name, given name",
    "lastname, firstname", "firstname lastname", "surname, forename",
    "doe, john", "john doe", "doe, jane", "jane doe",
    "author, an", "name, your", "your name",
})

# Words that name a POSITION in a name rather than naming a person.
_SLOT_WORDS = frozenset({
    "family", "given", "first", "last", "sur", "fore", "middle",
    "firstname", "lastname", "surname", "forename", "givenname",
    "familyname", "fullname",
})
_NAME_WORDS = frozenset({"name", "names"})
_TODO_WORDS = frozenset({
    "your", "my", "xxx", "xx", "tbd", "todo", "tba", "placeholder",
    "example", "insert", "replace", "here", "fixme", "author",
})


def looks_like_a_placeholder(name: str) -> str | None:
    """Why ``name`` is not a person's name, or None if it may be.

    Conservative by design. A false positive blocks a real author, whose only
    recourse is to argue with a script, so every rule here is one that no
    real personal name triggers: underscores and angle brackets do not occur
    in names, and neither do words like "your" or "TBD". The combination
    rules fire only when a string is built entirely out of words describing
    the slots of a name.
    """
    raw = (name or "").strip()
    if not raw:
        return "is empty"
    if "_" in raw:
        return "contains an underscore, which no personal name uses"
    if "<" in raw or ">" in raw:
        return "contains angle brackets, so it is still a template"
    if PLACEHOLDER.lower() in raw.lower():
        # placeholder_fields catches this during its tree walk, but
        # set_author checks only this function, so it is tested here too.
        return f"contains {PLACEHOLDER!r}, so it is still the template"
    if " ".join(raw.lower().split()) in EXAMPLE_NAMES:
        return "is the example name from the documentation"

    flat = raw.replace("_", " ").replace("-", " ")
    for ch in ".,;:":
        flat = flat.replace(ch, " ")
    tokens = set(flat.lower().split())

    if tokens & _TODO_WORDS:
        word = sorted(tokens & _TODO_WORDS)[0]
        return f"contains {word!r}, which marks text still to be filled in"
    if (tokens & _SLOT_WORDS) and (tokens & _NAME_WORDS):
        return "names a position in a name rather than a name"
    if len(tokens) >= 2 and tokens <= _SLOT_WORDS:
        return "is built only from words naming the parts of a name"
    return None


def placeholder_fields(root: Path) -> list[str]:
    """Metadata fields still carrying the template text.

    A Zenodo record is immutable once published and its DOI is permanent, so
    a deposit uploaded with "FILL IN: Family name, Given name" as the author
    cannot be quietly corrected afterwards: it needs a new version, and the
    bad one stays resolvable. Cheaper to refuse to build it.
    """
    path = root / ".zenodo.json"
    if not path.is_file():
        return [".zenodo.json is missing"]
    raw = path.read_text()
    try:
        meta = json.loads(raw)
    except json.JSONDecodeError as exc:
        # This file is edited by hand, so malformed JSON is the most likely
        # thing to go wrong with it. A stack trace tells the person who just
        # edited it nothing about which character to change.
        lines = raw.splitlines()
        detail = [f".zenodo.json is not valid JSON: {exc.msg} "
                  f"at line {exc.lineno}, column {exc.colno}"]
        if 1 <= exc.lineno <= len(lines):
            detail.append(f"    {exc.lineno:>3} | {lines[exc.lineno - 1]}")
            detail.append("        | " + " " * (exc.colno - 1) + "^")
        detail.append("    JSON allows no trailing commas and no empty "
                      "values: delete the whole line, including its")
        detail.append("    comma, rather than just the text between the "
                      "quotes.")
        return detail
    found = []

    def walk(node, trail):
        if isinstance(node, dict):
            for k, v in node.items():
                walk(v, f"{trail}.{k}" if trail else k)
        elif isinstance(node, list):
            for i, v in enumerate(node):
                walk(v, f"{trail}[{i}]")
        elif isinstance(node, str) and PLACEHOLDER in node:
            found.append(trail)

    walk(meta, "")

    # An example name is indistinguishable from a real one to the template
    # check above, so it is tested separately and by value.
    for i, creator in enumerate(meta.get("creators") or []):
        value = str(creator.get("name", ""))
        why = looks_like_a_placeholder(value)
        if why:
            found.append(f"creators[{i}].name {why}: {value!r}")

    return found


def set_author(root: Path, name: str, orcid: str | None = None,
               affiliation: str | None = None) -> int:
    """Write the creator block through a JSON parser, not a text editor.

    Hand-editing this file broke it once: deleting the text between the quotes
    of a value leaves "name": with nothing after it, which is not JSON, and
    the script then could not read any metadata at all. Going through
    json.load and json.dump makes that class of mistake impossible, and
    removes the orcid key outright rather than leaving it empty.
    """
    path = root / ".zenodo.json"
    if not path.is_file():
        log.error(".zenodo.json is missing; cannot set the author")
        return 2
    try:
        meta = json.loads(path.read_text())
    except json.JSONDecodeError as exc:
        log.error(".zenodo.json is not valid JSON (%s at line %d), so it "
                  "cannot be edited in place.", exc.msg, exc.lineno)
        log.error("Restore it from git first:  git checkout .zenodo.json")
        return 2

    why = looks_like_a_placeholder(name)
    if why:
        log.error("%r %s.", name, why)
        log.error("This needs the name that will appear on the paper. Type it")
        log.error("out; do not paste the example from any instructions, "
                  "including mine.")
        return 2
    if "," not in name:
        log.warning("Zenodo expects 'Family, Given'. Recording %r as given.",
                    name)

    creators = meta.setdefault("creators", [{}])
    if not creators:
        creators.append({})
    creator = creators[0]
    creator["name"] = name
    if affiliation:
        creator["affiliation"] = affiliation
    if orcid:
        creator["orcid"] = orcid
    else:
        creator.pop("orcid", None)

    path.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n")
    log.info("set creators[0].name = %r", name)
    log.info("orcid %s", f"= {orcid!r}" if orcid else "removed")
    remaining = placeholder_fields(root)
    if remaining:
        log.warning("still incomplete: %s", ", ".join(remaining))
        return 0
    log.info("metadata is now complete")
    return 0


def git_commit(root: Path) -> str | None:
    try:
        r = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"],
                           capture_output=True, text=True, timeout=30)
        return r.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def build_manifest(root: Path, paths: list[Path]) -> dict:
    return {
        "created_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git_commit": git_commit(root),
        "n_files": len(paths),
        "files": [{"path": str(p), "bytes": (root / p).stat().st_size,
                   "sha256": sha256(root / p)} for p in paths],
        "dbaasp_snapshot": cache_fingerprint(root),
        "excluded_on_purpose": {
            str(DBAASP_CACHE): "third-party records; see module docstring",
            "data/interim, data/processed": "regenerated by the pipeline",
        },
    }


def verify(root: Path, manifest_path: Path) -> int:
    man = json.loads(manifest_path.read_text())
    bad = []
    for entry in man["files"]:
        p = root / entry["path"]
        if not p.is_file():
            bad.append((entry["path"], "missing"))
        elif sha256(p) != entry["sha256"]:
            bad.append((entry["path"], "digest differs"))
    if bad:
        for path, why in bad:
            log.error("  %-52s %s", path, why)
        log.error("%d of %d files do not match", len(bad), man["n_files"])
        return 1
    log.info("all %d files match the manifest", man["n_files"])
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="dist",
                    help="directory for the archive and manifest")
    ap.add_argument("--check", action="store_true",
                    help="verify an existing manifest instead of building")
    ap.add_argument("--name", default="speciamp-deposit")
    ap.add_argument("--set-author", metavar="'Surawut, Anan'",
                    help="write the creator name into .zenodo.json safely, "
                         "instead of hand-editing JSON. Family name, a "
                         "comma, then given name")
    ap.add_argument("--orcid", metavar="0000-0000-0000-0000",
                    help="ORCID to record with --set-author; omitted, the "
                         "field is removed rather than left blank")
    ap.add_argument("--affiliation",
                    help="override the affiliation recorded with --set-author")
    ap.add_argument("--allow-placeholder", action="store_true",
                    help="build even though .zenodo.json is incomplete "
                         "(for a dry run; never for an upload)")
    args = ap.parse_args()

    if args.set_author:
        rc = set_author(REPO_ROOT, args.set_author, args.orcid,
                        args.affiliation)
        if rc or not args.check:
            return rc

    out = Path(args.out)
    if args.check:
        return verify(REPO_ROOT, out / "MANIFEST.json")

    gaps = placeholder_fields(REPO_ROOT)
    malformed = any("not valid JSON" in g or "is missing" in g for g in gaps)
    if malformed:
        # Not something --allow-placeholder should wave through: the file
        # cannot be read at all, so no metadata would reach Zenodo.
        log.error("refusing to build: .zenodo.json cannot be read")
        for line in gaps:
            log.error("  %s", line)
        return 2
    if gaps and not args.allow_placeholder:
        log.error("refusing to build: .zenodo.json still has template text")
        for field in gaps:
            log.error("    %s", field)
        log.error("")
        log.error("A Zenodo DOI is permanent and the record is immutable once")
        log.error("published, so this cannot be fixed after uploading. Edit")
        log.error(".zenodo.json, or pass --allow-placeholder for a dry run.")
        return 2

    out.mkdir(parents=True, exist_ok=True)
    paths = collect(REPO_ROOT)
    if not paths:
        log.error("nothing collected; run from the repository")
        return 1

    manifest = build_manifest(REPO_ROOT, paths)
    (out / "MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n")

    archive = out / f"{args.name}.tar.gz"
    with tarfile.open(archive, "w:gz") as tf:
        for p in paths:
            tf.add(REPO_ROOT / p, arcname=str(Path(args.name) / p))
        tf.add(out / "MANIFEST.json",
               arcname=str(Path(args.name) / "MANIFEST.json"))

    snap = manifest["dbaasp_snapshot"]
    log.info("%d files -> %s (%.1f MB)",
             len(paths), archive, archive.stat().st_size / 1e6)
    log.info("manifest -> %s", out / "MANIFEST.json")
    if snap.get("present"):
        log.info("DBAASP snapshot pinned but NOT shipped: %d files, "
                 "rollup %s", snap["n_files"], snap["rollup_sha256"][:16])
    else:
        log.info("no DBAASP cache found locally; manifest records that")
    if gaps:
        log.warning("\nDRY RUN: .zenodo.json is incomplete (%d field(s)). "
                    "Do not upload this archive.", len(gaps))
    else:
        log.info("\nMetadata is complete. Ready to upload %s", archive.name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
