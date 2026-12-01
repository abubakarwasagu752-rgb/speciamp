"""Guards on what the repository is allowed to contain.

This file exists because of a specific incident. A Downloads folder was
copied inside the working tree, `git add -A` staged all of it, and 230 files
went to a public GitHub repository: around fifteen publisher PDFs licensed
for personal use, an unpublished PhD proposal, an electronic thesis, a
document carrying a third party's name, and a pirated Adobe installer. The
push reported 133 MiB and the checks that ran afterwards looked only for the
two things that had been thought of in advance -- the DBAASP cache and the
raster figures -- so both passed while everything else went up unnoticed.

The lesson is the shape of the check, not the particular files. A test that
enumerates what is FORBIDDEN only ever catches what someone already
imagined. These tests enumerate what is ALLOWED, so anything new has to be
admitted deliberately.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]

# Every top-level path a tracked file may live under. Adding to a published
# repository is not reversible in the way deleting a local file is, so this
# list is meant to be edited consciously.
ALLOWED_TOP_LEVEL = {
    "src", "scripts", "tests", "data", "paper", "figures",
    "figures_submission", "tables",
    "README.md", "LICENSE", "CITATION.cff", "pyproject.toml",
    ".gitignore", ".zenodo.json", ".github", "run_pipeline.sh",
}

# Nothing the project produces or needs is this large. The vector figures
# are tens of kilobytes; the biggest source file is well under one.
MAX_TRACKED_BYTES = 2 * 1024 * 1024


def tracked_files() -> list[str]:
    try:
        out = subprocess.run(["git", "-C", str(REPO_ROOT), "ls-files"],
                             capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.SubprocessError) as exc:  # pragma: no cover
        pytest.skip(f"git unavailable: {exc}")
    if out.returncode != 0:  # pragma: no cover
        pytest.skip("not a git repository")
    return [line for line in out.stdout.splitlines() if line.strip()]


def test_every_tracked_file_is_somewhere_allowed():
    """An allow-list, so a new directory has to be admitted on purpose."""
    files = tracked_files()
    assert files, "no tracked files; is this a git checkout?"
    stray = sorted({f.split("/", 1)[0] for f in files} - ALLOWED_TOP_LEVEL)
    assert not stray, (
        f"tracked files under unexpected top-level paths: {stray}. "
        "If one of these belongs in the repository, add it to "
        "ALLOWED_TOP_LEVEL deliberately. If it does not, it was staged by "
        "accident -- check `git status` before committing.")


def test_no_tracked_file_is_unreasonably_large():
    """Size is the symptom that was visible and went unread.

    The push that carried the accident reported 133 MiB and that was treated
    as a question about efficiency rather than about contents.
    """
    too_big = []
    for rel in tracked_files():
        path = REPO_ROOT / rel
        if path.is_file() and path.stat().st_size > MAX_TRACKED_BYTES:
            too_big.append((rel, path.stat().st_size))
    assert not too_big, (
        "tracked files over "
        f"{MAX_TRACKED_BYTES // (1024 * 1024)} MB: "
        + ", ".join(f"{r} ({n / 1e6:.1f} MB)" for r, n in too_big))


#: Directories holding the project's own generated output. A document
#: format is allowed here and nowhere else.
OWN_OUTPUT = ("figures/", "figures_submission/", "paper/", "tables/")


@pytest.mark.parametrize("suffix", [".pdf", ".pptx", ".docx"])
def test_documents_are_tracked_only_as_project_output(suffix):
    """Third-party documents were the incident; our own exports are not.

    Publisher PDFs are licensed to a reader and not for redistribution, so
    none may be tracked. A figure exported as PDF, or the manuscript's
    tables built as .docx by scripts/make_tables_docx.py, are the project's
    own output and live in the directories named above. The exemption is by
    directory rather than by filename so that a stray download cannot pass
    by being given a plausible name.
    """
    offenders = [f for f in tracked_files()
                 if f.lower().endswith(suffix)
                 and not f.startswith(OWN_OUTPUT)]
    assert not offenders, f"tracked {suffix} files: {offenders}"


@pytest.mark.parametrize("suffix", [
    ".exe", ".msi", ".dmg", ".iso", ".bin", ".zip", ".rar", ".7z", ".tgz",
])
def test_executables_and_archives_are_never_tracked(suffix):
    """No directory is exempt.

    The incident included a pirated installer. An executable or archive is
    not project output wherever it sits, so unlike the document formats
    above this check has no exemption at all.
    """
    offenders = [f for f in tracked_files() if f.lower().endswith(suffix)]
    assert not offenders, f"tracked {suffix} files: {offenders}"


def test_gitignore_covers_the_directories_people_copy_in():
    rules = {ln.strip() for ln in
             (REPO_ROOT / ".gitignore").read_text().splitlines()
             if ln.strip() and not ln.lstrip().startswith("#")}
    for rule in ("Downloads/", "*.zip", "*.exe"):
        assert rule in rules, f"missing .gitignore rule: {rule}"


def test_transfer_scripts_are_not_tracked():
    """apply_updateN.sh are one-off transfer helpers, not part of the work."""
    strays = [f for f in tracked_files()
              if Path(f).name.startswith("apply_update")]
    assert not strays, f"transfer scripts tracked: {strays}"
