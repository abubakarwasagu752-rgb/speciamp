"""Guard: pH coverage must be counted from explicit pH only.

A medium-inferred pH is a nominal number attached to a medium name, not a
measurement. Counting it as pH variation inflates both the multi-pH peptide
count and the interquartile spread, and audit_ph_coverage's verdict thresholds
then fire on the inflated figures -- which is how a corpus with no usable pH
signal can be reported as usable. That is the bug these tests pin.
"""

from __future__ import annotations

from speciamp.data.dbaasp import (
    ActivityRecord,
    audit_ph_coverage,
    coerce_text,
    extract_activities,
    infer_ph_from_medium,
)


def _rec(seq: str, ph: float | None, source: str, value: float = 8.0):
    return ActivityRecord(
        peptide_id=seq, peptide_name=seq, sequence=seq,
        target_species="Listeria monocytogenes", target_group="gram+",
        value=value, unit="µg/ml", measure="MIC",
        medium="MHB", ph=ph, ph_source=source,
    )


def test_medium_inferred_ph_is_not_counted_as_variation():
    """Two inferred pH values for one peptide are not two measurements."""
    recs = [_rec("AAA", 7.4, "medium_inferred"),
            _rec("AAA", 6.5, "medium_inferred")]
    rep = audit_ph_coverage(recs)
    assert rep.n_peptides_with_multiple_ph == 0
    # ...but the inflated figure is still reported, because the gap is the point.
    assert rep.n_peptides_with_multiple_ph_incl_inferred == 1


def test_explicit_ph_is_counted_as_variation():
    recs = [_rec("AAA", 5.0, "explicit"), _rec("AAA", 7.0, "explicit")]
    rep = audit_ph_coverage(recs)
    assert rep.n_peptides_with_multiple_ph == 1


def test_range_midpoint_counts_as_explicit():
    """A stated pH range is a measurement; its midpoint is usable."""
    recs = [_rec("AAA", 5.0, "range_midpoint"), _rec("AAA", 7.0, "explicit")]
    assert audit_ph_coverage(recs).n_peptides_with_multiple_ph == 1


def test_verdict_not_rescued_by_inferred_ph():
    """The headline verdict must rest on explicit pH alone.

    Forty peptides each with two medium-inferred pH values a full unit apart
    would clear the USABLE thresholds if inferred pH were counted. It must not.
    """
    recs = []
    for i in range(40):
        seq = f"PEP{i:03d}"
        recs += [_rec(seq, 6.5, "medium_inferred"), _rec(seq, 7.5, "medium_inferred")]
    rep = audit_ph_coverage(recs)
    assert rep.n_peptides_with_multiple_ph == 0
    assert rep.n_peptides_with_multiple_ph_incl_inferred == 40
    assert not rep.verdict.startswith("USABLE")
    assert rep.verdict.startswith("INSUFFICIENT")


def test_spread_excludes_inferred_values():
    """IQR driving the verdict is explicit-only; the other is reported too."""
    recs = [_rec("A", 7.0, "explicit"), _rec("B", 7.0, "explicit"),
            _rec("C", 7.0, "explicit"), _rec("D", 7.0, "explicit"),
            _rec("E", 3.0, "medium_inferred"), _rec("F", 9.0, "medium_inferred")]
    rep = audit_ph_coverage(recs)
    assert rep.ph_iqr == (7.0, 7.0), "explicit values are all 7.0"
    assert rep.ph_iqr_incl_inferred is not None
    lo, hi = rep.ph_iqr_incl_inferred
    assert hi - lo > 0.0, "inferred values widen the inflated spread"


def test_empty_corpus_is_handled():
    rep = audit_ph_coverage([])
    assert rep.n_records == 0
    assert "No records" in rep.verdict


# ---------------------------------------------------------------------------
# Schema drift: fields that arrive as objects instead of strings
# ---------------------------------------------------------------------------

def test_infer_ph_accepts_object_medium():
    """DBAASP returns medium as an object in some responses.

    Passing the dict through killed scripts/audit_data.py outright with
    AttributeError: 'dict' object has no attribute 'lower', so the audit could
    not be regenerated at all and a stale report stayed in place.
    """
    assert infer_ph_from_medium({"id": 3, "name": "Mueller-Hinton broth"}) \
        == infer_ph_from_medium("Mueller-Hinton broth")
    assert infer_ph_from_medium({"id": 3}) is None
    assert infer_ph_from_medium(None) is None
    assert infer_ph_from_medium("") is None
    assert infer_ph_from_medium([{"name": "MHB"}]) == infer_ph_from_medium("MHB")


def test_coerce_text_shapes():
    assert coerce_text("MHB") == "MHB"
    assert coerce_text({"name": "MHB"}) == "MHB"
    assert coerce_text({"label": "MHB"}) == "MHB"
    assert coerce_text(["a", "b"]) == "a b"
    assert coerce_text(None) == ""
    assert coerce_text({}) == ""
    assert coerce_text(7.4) == "7.4"
    # Unnamed object: fall back to its scalar values rather than a repr.
    got = coerce_text({"x": "alpha", "y": "beta"})
    assert "alpha" in got and "beta" in got and "{" not in got


def test_object_medium_does_not_leak_repr_into_notes():
    """A repr in the notes would be scanned by the pH parser.

    str({'id': 3, 'name': 'MHB'}) contains braces and quotes; if that reaches
    the free-text field, parse_ph searches it for a stated pH. The flattened
    text must carry the name and nothing else.
    """
    recs = extract_activities({
        "id": 1, "name": "test", "sequence": "AAAA",
        "targetActivities": [{
            "concentration": "16",
            "medium": {"id": 3, "name": "Mueller-Hinton broth"},
            "targetSpecies": "Listeria monocytogenes",
        }],
    })
    assert len(recs) == 1
    assert recs[0].medium is not None
    assert "{" not in recs[0].medium and "'" not in recs[0].medium
    assert "Mueller-Hinton" in recs[0].medium
    # pH came from the medium mapping, not from text inside a repr.
    assert recs[0].ph_source == "medium_inferred"


def test_extract_activities_survives_object_fields():
    """The whole row must still be produced, not dropped."""
    recs = extract_activities({
        "id": 2, "name": "t2", "sequence": "KKKK",
        "targetActivities": [{
            "concentration": "8",
            "medium": {"id": 9},
            "note": {"text": "assayed at pH 5.5"},
            "targetSpecies": "Escherichia coli",
        }],
    })
    assert len(recs) == 1
    # The pH is stated in an object-valued note; flattening must expose it.
    assert recs[0].ph == 5.5
    assert recs[0].has_explicit_ph
