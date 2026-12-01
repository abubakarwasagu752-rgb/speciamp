"""Tests for the Zenodo deposit assembly.

The deposit is the artefact a reader uses to check the paper, and the two
ways it can fail quietly are shipping a third party's records that this
project has no clear right to redistribute, and shipping a manifest whose
digests do not match the files beside it.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def deposit():
    spec = importlib.util.spec_from_file_location(
        "_deposit", REPO_ROOT / "scripts" / "make_deposit.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_dbaasp_records_are_never_collected(deposit):
    """The deposit must not redistribute DBAASP's records.

    Its data access policy says the data is public domain and freely
    distributable with acknowledgement; its terms document also carries a
    clause headed "Non-Distribution of Data". This project does not resolve
    that tension, it avoids depending on the answer.
    """
    paths = [str(p) for p in deposit.collect(REPO_ROOT)]
    assert paths
    assert not [p for p in paths if "dbaasp_cache" in p]
    assert not [p for p in paths if p.startswith("data/raw")]


def test_regenerable_data_is_not_collected(deposit):
    """interim and processed are rebuilt by the pipeline; shipping is noise."""
    paths = [str(p) for p in deposit.collect(REPO_ROOT)]
    assert not [p for p in paths
                if p.startswith(("data/interim", "data/processed"))]


def test_hand_curated_inputs_are_collected(deposit):
    """These cannot be regenerated, so omitting them breaks reproduction."""
    paths = {str(p) for p in deposit.collect(REPO_ROOT)}
    assert "data/external/measured_pka.csv" in paths
    assert "data/external/checkerboard_literature.csv" in paths


def test_bytecode_and_caches_are_excluded(deposit):
    assert deposit.excluded(Path("src/speciamp/__pycache__/x.cpython-313.pyc"))
    assert deposit.excluded(Path("src/x.pyc"))
    assert deposit.excluded(Path("reports/.DS_Store"))
    assert not deposit.excluded(Path("src/speciamp/models/ml.py"))
    # A directory name must match a whole path component, not a substring.
    assert not deposit.excluded(Path("src/pycache_notes.py"))


def test_cache_fingerprint_pins_without_shipping(deposit):
    """A snapshot is identified by digest, not reproduced."""
    fp = deposit.cache_fingerprint(REPO_ROOT)
    assert "present" in fp
    assert "note" in fp
    if fp["present"]:
        assert len(fp["rollup_sha256"]) == 64
        assert fp["n_files"] > 0


def test_manifest_digests_match_the_files(deposit, tmp_path):
    paths = deposit.collect(REPO_ROOT)[:12]
    man = deposit.build_manifest(REPO_ROOT, paths)
    assert man["n_files"] == len(paths)
    for entry in man["files"]:
        assert len(entry["sha256"]) == 64
        assert entry["bytes"] == (REPO_ROOT / entry["path"]).stat().st_size
    # Round-trips as JSON, which is how Zenodo and the reader will see it.
    assert json.loads(json.dumps(man))["n_files"] == len(paths)


def test_zenodo_metadata_is_valid_and_acknowledges_dbaasp():
    """The acknowledgement is a condition of the data access policy."""
    meta = json.loads((REPO_ROOT / ".zenodo.json").read_text())
    assert meta["upload_type"] == "software"
    assert meta["license"] == "mit"  # Zenodo requires lowercase SPDX
    assert meta["creators"]
    assert "DBAASP" in meta["notes"]
    assert "DBAASP" in meta["description"]
    # Says plainly that the records are not included.
    assert "not redistributed" in meta["description"].lower()


def test_build_refuses_while_metadata_is_a_placeholder(deposit, tmp_path):
    """A Zenodo DOI is permanent, so this must fail closed, not warn.

    The previous version of this script printed "remaining by hand: fill the
    author block" on every run, including runs after the block was filled, so
    it could not tell the user whether they were done. Worse, it built the
    archive anyway. A record published with template text as the author cannot
    be corrected: the DOI stays resolvable and only a new version can be
    added.
    """
    gaps = deposit.placeholder_fields(REPO_ROOT)
    if not gaps:
        pytest.skip("metadata is filled in; nothing to refuse")
    # Substring, not list membership: the message carries the reason and the
    # offending value, and an earlier version of this assertion used `in` on
    # the list, so it broke the moment the message gained any detail.
    assert any("creators[0].name" in g for g in gaps)


def test_placeholder_detection_walks_nested_metadata(deposit, tmp_path):
    """Template text anywhere must be found, not just in known fields."""
    meta = {
        "title": "fine",
        "creators": [{"name": "Real, Name"},
                     {"name": "FILL IN: Family name, Given name"}],
        "nested": {"deep": ["ok", {"deeper": "FILL IN something"}]},
    }
    (tmp_path / ".zenodo.json").write_text(json.dumps(meta))
    gaps = deposit.placeholder_fields(tmp_path)
    assert "creators[1].name" in gaps
    assert "nested.deep[1].deeper" in gaps
    assert not [g for g in gaps if g.startswith("title")]


def test_placeholder_detection_passes_clean_metadata(deposit, tmp_path):
    (tmp_path / ".zenodo.json").write_text(json.dumps(
        {"title": "t", "creators": [{"name": "Real, Name"}]}))
    assert deposit.placeholder_fields(tmp_path) == []


def test_missing_metadata_is_reported_not_ignored(deposit, tmp_path):
    assert deposit.placeholder_fields(tmp_path) == [".zenodo.json is missing"]


def test_malformed_metadata_is_reported_with_the_offending_line(deposit,
                                                                tmp_path):
    """A hand-edited file fails this way, so the message must be usable.

    Deleting the text between a value's quotes leaves `"name":` with nothing
    after it. The first version of this script answered that with a
    JSONDecodeError traceback, which tells the person who just edited the file
    nothing about which character to change.
    """
    (tmp_path / ".zenodo.json").write_text(
        '{\n  "creators": [\n    {\n      "name": \n    }\n  ]\n}\n')
    gaps = deposit.placeholder_fields(tmp_path)
    assert any("not valid JSON" in g for g in gaps)
    assert any("line 5" in g or "line 4" in g for g in gaps)
    # Shows the line and points at the column.
    assert any("^" in g for g in gaps)
    # Says what to do, since the cause is almost always an emptied value.
    assert any("trailing comma" in g for g in gaps)


def test_set_author_writes_valid_json(deposit, tmp_path):
    """Going through a parser makes the hand-editing failure impossible."""
    (tmp_path / ".zenodo.json").write_text(json.dumps({
        "title": "t",
        "creators": [{"name": "FILL IN: Family name, Given name",
                      "affiliation": "A", "orcid": "FILL IN or delete"}],
    }))
    assert deposit.set_author(tmp_path, "Surawut, Anan") == 0
    meta = json.loads((tmp_path / ".zenodo.json").read_text())
    assert meta["creators"][0]["name"] == "Surawut, Anan"
    # An absent ORCID is removed, never left as an empty string.
    assert "orcid" not in meta["creators"][0]
    assert meta["creators"][0]["affiliation"] == "A"
    assert meta["title"] == "t"
    assert deposit.placeholder_fields(tmp_path) == []


def test_set_author_records_an_orcid_when_given(deposit, tmp_path):
    (tmp_path / ".zenodo.json").write_text(json.dumps(
        {"creators": [{"name": "FILL IN: x"}]}))
    deposit.set_author(tmp_path, "Surawut, Anan", "0000-0002-1825-0097")
    meta = json.loads((tmp_path / ".zenodo.json").read_text())
    assert meta["creators"][0]["orcid"] == "0000-0002-1825-0097"


def test_set_author_refuses_an_unreadable_file(deposit, tmp_path):
    """Editing in place cannot fix a file that will not parse."""
    (tmp_path / ".zenodo.json").write_text('{"creators": [{"name": }]}')
    assert deposit.set_author(tmp_path, "Surawut, Anan") == 2
    assert deposit.set_author(tmp_path / "nope", "Surawut, Anan") == 2


def test_example_name_copied_from_documentation_is_rejected(deposit, tmp_path):
    """The hole the PLACEHOLDER check left open.

    An example name contains no template marker, so it passed every check and
    would have minted a permanent DOI crediting a person who does not exist.
    This happened: the documented example was pasted verbatim into
    --set-author and the build reported metadata complete.
    """
    (tmp_path / ".zenodo.json").write_text(json.dumps(
        {"creators": [{"name": "Family, Given"}]}))
    gaps = deposit.placeholder_fields(tmp_path)
    assert any("example name" in g for g in gaps)
    assert any("creators[0].name" in g for g in gaps)

    # And refused at the point of writing, not only at the point of building.
    assert deposit.set_author(tmp_path, "Family, Given") == 2
    assert deposit.set_author(tmp_path, "GIVEN FAMILY") == 2
    assert deposit.set_author(tmp_path, "  john doe  ") == 2


def test_a_real_name_is_accepted(deposit, tmp_path):
    (tmp_path / ".zenodo.json").write_text(json.dumps(
        {"creators": [{"name": "FILL IN: x"}]}))
    assert deposit.set_author(tmp_path, "Surawut, Anan") == 0
    assert deposit.placeholder_fields(tmp_path) == []


def test_an_empty_creator_name_is_reported(deposit, tmp_path):
    (tmp_path / ".zenodo.json").write_text(json.dumps(
        {"creators": [{"name": "   "}]}))
    assert any("empty" in g for g in deposit.placeholder_fields(tmp_path))


def test_the_rejection_message_offers_no_copyable_example(deposit, tmp_path,
                                                          caplog):
    """A message must not hand the user another string to paste.

    The first version of this guard ended with "Pass your own name as
    'Family, Given'", quoting the exact value it had refused one line above.
    Tested against what is actually logged rather than against the source,
    so rewording the message cannot quietly break the check.
    """
    (tmp_path / ".zenodo.json").write_text(json.dumps(
        {"creators": [{"name": "FILL IN: x"}]}))
    with caplog.at_level("ERROR"):
        assert deposit.set_author(tmp_path, "Family, Given") == 2
    # getMessage() already applies the record's args; formatting again
    # raises TypeError on any message whose text contains a literal %.
    advice = "\n".join(r.getMessage() for r in caplog.records)
    assert advice.strip()
    # The refused value may be echoed once, to say what was wrong with it.
    assert advice.count("Family, Given") <= 1
    # No OTHER example is offered as a model to copy.
    for example in deposit.EXAMPLE_NAMES - {"family, given"}:
        assert example not in advice.lower(), example


# ---------------------------------------------------------------------------
# Placeholder names are caught by shape, not by a list
# ---------------------------------------------------------------------------

# Each of these got past a previous version of the guard, or is the obvious
# next thing an instruction might say. A blocklist cannot anticipate the
# wording; these are here as regression cases, not as the mechanism.
NOT_NAMES = [
    "Family, Given",
    "YOUR_FAMILY_NAME, YOUR_GIVEN_NAME",
    "your_name_here",
    "<Family name>, <Given name>",
    "FILL IN: Family name, Given name",
    "family name, given name",
    "Lastname, Firstname",
    "Surname, Forename",
    "John Doe",
    "Jane Doe",
    "TBD",
    "TODO",
    "XXX, XXX",
    "Insert name here",
    "Your Name",
    "My Name",
    "replace this",
    "",
    "    ",
]

# Real names, including ones built to be adversarial: Firsova, Lastovka and
# Familian contain "firs", "last" and "famil" as substrings, so a guard that
# matched on substrings rather than whole words would reject real people.
REAL_NAMES = [
    "Surawut, Anan",
    "O'Brien, Se\u00e1n",
    "van der Berg, Jan",
    "M\u00fcller, Hans-Peter",
    "Nguyen, Thi Minh",
    "Li, Ming",
    "Garc\u00eda L\u00f3pez, Mar\u00eda",
    "Firsova, Olga",
    "Lastovka, Petr",
    "Familian, Noor",
    "Given-Smith, Robert",
]


@pytest.mark.parametrize("value", NOT_NAMES)
def test_placeholder_shapes_are_rejected(deposit, value):
    assert deposit.looks_like_a_placeholder(value) is not None, value


@pytest.mark.parametrize("value", REAL_NAMES)
def test_real_names_are_accepted(deposit, value):
    """A false positive blocks a real author, whose only recourse is to
    argue with a script, so this direction matters more than the other."""
    assert deposit.looks_like_a_placeholder(value) is None, value


def test_set_author_refuses_every_placeholder_shape(deposit, tmp_path):
    """The guard must bite at the point of writing, not only at build."""
    (tmp_path / ".zenodo.json").write_text(json.dumps(
        {"creators": [{"name": "FILL IN: x"}]}))
    for value in NOT_NAMES:
        assert deposit.set_author(tmp_path, value) == 2, value
    # The file is left as it was, never half-written.
    meta = json.loads((tmp_path / ".zenodo.json").read_text())
    assert meta["creators"][0]["name"] == "FILL IN: x"


# ---------------------------------------------------------------------------
# Published metadata
# ---------------------------------------------------------------------------

def test_metadata_is_complete_and_has_both_authors():
    """The deposit is citable, so the author list is part of the record."""
    meta = json.loads((REPO_ROOT / ".zenodo.json").read_text())
    names = [c["name"] for c in meta["creators"]]
    assert len(names) >= 2
    for name in names:
        assert "," in name, f"Zenodo expects 'Family, Given': {name!r}"
    assert all(c.get("affiliation") for c in meta["creators"])


def test_citation_cff_agrees_with_zenodo_metadata():
    """Two files stating the authorship diverge unless something checks.

    GitHub renders CITATION.cff as the repository's citation and Zenodo reads
    .zenodo.json for the DOI record, so a reader can be given two different
    author lists for the same work.
    """
    cff_path = REPO_ROOT / "CITATION.cff"
    assert cff_path.is_file()
    cff = cff_path.read_text()
    meta = json.loads((REPO_ROOT / ".zenodo.json").read_text())
    for creator in meta["creators"]:
        family, given = [p.strip() for p in creator["name"].split(",", 1)]
        assert f"family-names: {family}" in cff, family
        assert f"given-names: {given}" in cff, given
    assert meta["license"].lower() in cff.lower()


def test_citation_cff_has_no_placeholder(deposit):
    """The same guard, applied to the other file carrying the author list."""
    cff = (REPO_ROOT / "CITATION.cff").read_text()
    for line in cff.splitlines():
        if "names:" in line:
            value = line.split(":", 1)[1].strip()
            if value:
                assert deposit.looks_like_a_placeholder(value) is None, line


def test_deposit_carries_the_figures_and_tables(deposit):
    """A deposit is an archive, not a history.

    The rasterised figures are kept out of git because they are large and
    regenerable, which is right for a repository and wrong for the published
    record: a reader should not have to rebuild the submission files.
    """
    paths = {str(p) for p in deposit.collect(REPO_ROOT)}
    if not (REPO_ROOT / "figures").is_dir():
        pytest.skip("figures not generated in this tree")
    assert any(p.startswith("figures/") for p in paths)


def test_raster_figures_are_not_tracked_by_git():
    """Committing them would add about 5.5 MB to history per regeneration."""
    # Line-exact, not substring. A substring test matches the unrelated
    # paper/figures/*.pdf rule that already exists, which is how a rule for
    # one directory gets read as a rule for another.
    rules = {ln.strip() for ln in
             (REPO_ROOT / ".gitignore").read_text().splitlines()
             if ln.strip() and not ln.lstrip().startswith("#")}
    assert "figures/*.png" in rules
    assert "figures/*.tiff" in rules
    # The vector versions must NOT be ignored: they are the authoritative
    # figures and they diff.
    assert "figures/*.svg" not in rules
    assert "figures/*.pdf" not in rules
