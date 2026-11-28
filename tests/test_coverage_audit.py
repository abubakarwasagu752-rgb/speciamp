"""Guard: pH coverage must be counted from explicit pH only.

A medium-inferred pH is a nominal number attached to a medium name, not a
measurement. Counting it as pH variation inflates both the multi-pH peptide
count and the interquartile spread, and audit_ph_coverage's verdict thresholds
then fire on the inflated figures -- which is how a corpus with no usable pH
signal can be reported as usable. That is the bug these tests pin.
"""

from __future__ import annotations

import pytest

from speciamp.data.dbaasp import (
    ActivityRecord,
    _name,
    _name_and_description,
    audit_ph_coverage,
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
    recs = [_rec("AAA", 5.0, "structured"), _rec("AAA", 7.0, "structured")]
    rep = audit_ph_coverage(recs)
    assert rep.n_peptides_with_multiple_ph == 1


def test_range_midpoint_counts_as_explicit():
    """A stated pH range is a measurement; its midpoint is usable."""
    recs = [_rec("AAA", 5.0, "note_range"), _rec("AAA", 7.0, "structured")]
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
    recs = [_rec("A", 7.0, "structured"), _rec("B", 7.0, "structured"),
            _rec("C", 7.0, "structured"), _rec("D", 7.0, "structured"),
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


def test_name_reads_controlled_vocabulary():
    assert _name("MHB") == "MHB"
    assert _name({"name": "MHB"}) == "MHB"
    assert _name({"value": "MHB"}) == "MHB"
    assert _name({"description": "Mueller-Hinton broth"}) == "Mueller-Hinton broth"
    assert _name(None) == ""
    assert _name({}) == ""
    assert _name({"name": "   "}) == "", "blank name falls through"
    # Strictly additive fallback: fires only when no vocabulary key is present.
    assert _name({"text": "assayed at pH 5.5"}) == "assayed at pH 5.5"
    assert _name({"name": "MHB", "text": "ignored"}) == "MHB", (
        "a present vocabulary key still wins, so no resolved case changes"
    )


def test_name_and_description_keeps_both_halves():
    """The abbreviation and the full name are in different fields.

    A medium arrives as {"name": "TSB", "description": "Tryptone Soya Broth"}.
    Matching on the abbreviation alone misses a lookup keyed on the full name
    and vice versa, so both must survive into the matched text.
    """
    v = {"name": "TSB", "description": "Tryptone Soya Broth"}
    got = _name_and_description(v)
    assert "TSB" in got and "Tryptone Soya Broth" in got
    assert _name(v) == "TSB", "the stored medium is the abbreviation alone"


def test_inference_matches_on_description_not_only_abbreviation():
    """Regression: inferring from the abbreviation alone loses records.

    An earlier version flattened the medium to its name before inference, so a
    medium whose abbreviation is absent from MEDIUM_NOMINAL_PH but whose full
    name is present resolved to no pH at all. On the full corpus that pushed
    roughly 15000 records into "no pH information".
    """
    assert infer_ph_from_medium(
        {"name": "ZZZ", "description": "Brain Heart Infusion"}) == 7.4
    assert infer_ph_from_medium({"name": "ZZZ"}) is None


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


def test_note_derived_ph_is_labelled_and_kept_out_of_the_verdict():
    """A pH in a note is never treated as an assay condition.

    This replaces a test that pinned the opposite behaviour as a known
    limitation. parse_ph matches "pH <number>" anywhere with no notion of
    context, so a purification buffer, a robustness annotation and a real
    assay condition all looked identical. The sentence below is adapted from
    Naimi 2022, where it describes reuterin production.

    The resolution was not a context filter but reading DBAASP's own ph field,
    which is curator-entered. Note-derived values still get parsed, because
    they are better than nothing for records with no structured pH, but they
    are labelled note_discrete and the coverage verdict ignores them.
    """
    recs = extract_activities({
        "id": 99, "name": "prep", "sequence": "AAAA",
        "targetActivities": [{
            "concentration": "16",
            "medium": {"id": 3, "name": "MHB"},
            "note": {"text": "cells were washed twice with 0.1 M potassium "
                             "phosphate buffer pH 7"},
            "targetSpecies": "Staphylococcus aureus",
        }],
    })
    assert len(recs) == 1
    assert recs[0].ph_source == "note_discrete"
    assert not recs[0].has_structured_ph
    rep = audit_ph_coverage(recs)
    assert rep.n_records_structured_ph == 0
    assert rep.n_peptides_with_multiple_ph_structured == 0


def test_structured_ph_outranks_a_contradicting_note():
    """The real DBAASP failure mode, from peptide 16418.

    Its note reads "Also with 0.008 mM ZnCl2, 0.006 mM NH4Cl, at pH 2 and 10"
    while the measurement was made in MHB. Reading the note put the record at
    pH 2.0, roughly five units from where it was measured, and took only the
    first of the two values listed. The structured field must win outright.
    """
    recs = extract_activities({
        "id": 16418, "sequence": "KKKK",
        "targetActivities": [{
            "concentration": "2", "ph": "5.5",
            "medium": {"name": "MHB", "description": "Mueller Hinton Broth"},
            "note": "Also with 0.008 mM ZnCl2, 0.006 mM NH4Cl, at pH 2 and 10",
            "targetSpecies": {"name": "Escherichia coli ATCC 25922"},
        }],
    })
    assert recs[0].ph == 5.5
    assert recs[0].ph_source == "structured"


def test_ionic_strength_is_charge_corrected():
    """I = 0.5 * sum(c z^2), so a 2:1 salt is three times a 1:1 salt."""
    def one(salt, mM):
        return extract_activities({
            "id": 1, "sequence": "AAAA",
            "targetActivities": [{"concentration": "4", "saltType": salt,
                                  "ionicStrength": mM,
                                  "targetSpecies": "E. coli"}],
        })[0]
    assert one("NaCl", "150").ionic_strength_M == pytest.approx(0.150)
    assert one("NaCl", "150").nacl_M == pytest.approx(0.150)
    assert one("CaCl2", "100").ionic_strength_M == pytest.approx(0.300)
    assert one("CaCl2", "100").nacl_M is None, "only NaCl fills nacl_M"
    assert one("FeCl3", "10").ionic_strength_M == pytest.approx(0.060)


def test_composite_condition_values_are_refused_not_guessed():
    """Picking one number out of a list is how the note route went wrong."""
    def one(**kw):
        return extract_activities({
            "id": 1, "sequence": "AAAA",
            "targetActivities": [{"concentration": "4",
                                  "targetSpecies": "E. coli", **kw}],
        })[0]
    assert one(ph="6.8/7.3/8.0").ph_source != "structured"
    assert one(saltType="NaCl", ionicStrength="137+2.7+10+1.8").ionic_strength_M is None
    assert one(saltType="NaCl", ionicStrength="342-500").ionic_strength_M is None
    assert one(saltType="NaCl", ionicStrength=".").ionic_strength_M is None
    assert one(saltType=".", ionicStrength="150").nacl_M is None


def test_range_midpoints_do_not_create_a_ph_axis():
    """A peptide with several tolerance ranges has not been measured at >1 pH.

    DBAASP condition text comes in two forms that parse identically:

        "MHB also at pH 6 and pH 8"   a condition actually tested
        "YPG within pH 5-8"           a tolerance range

    The midpoint of a tolerance range is nobody's measurement. A peptide
    carrying several such ranges with different midpoints looks like it varies
    in pH while nothing was ever measured at more than one, which would let a
    corpus with no pH axis return USABLE.
    """
    recs = [_rec("AAA", 6.5, "note_range"), _rec("AAA", 7.5, "note_range")]
    rep = audit_ph_coverage(recs)
    assert rep.n_peptides_with_multiple_ph_structured == 0
    assert rep.n_peptides_with_multiple_ph == 1, "still reported, just not trusted"
    assert rep.n_records_range_ph == 2
    assert rep.n_records_structured_ph == 0


def test_discrete_values_do_create_a_ph_axis():
    recs = [_rec("AAA", 6.0, "structured"), _rec("AAA", 8.0, "structured")]
    rep = audit_ph_coverage(recs)
    assert rep.n_peptides_with_multiple_ph_structured == 1
    assert rep.n_records_structured_ph == 2


def test_verdict_is_not_rescued_by_tolerance_ranges():
    """Forty peptides with two tolerance ranges each must not read USABLE."""
    recs = []
    for i in range(40):
        seq = f"PEP{i:03d}"
        recs += [_rec(seq, 5.5, "note_range"), _rec(seq, 7.5, "note_range")]
    rep = audit_ph_coverage(recs)
    assert rep.n_peptides_with_multiple_ph == 40
    assert rep.n_peptides_with_multiple_ph_structured == 0
    assert not rep.verdict.startswith("USABLE")


def test_summary_breakdown_sits_under_the_line_it_describes():
    """The discrete/range split belongs under explicit pH, not under NaCl.

    It was printed directly below the NaCl line, where it read as a breakdown
    of salt records. The two sub-counts sum to the explicit pH total, so the
    report asserted something false about a different quantity, and the error
    was invisible unless the reader happened to add the numbers up.
    """
    recs = [_rec("A", 7.0, "structured"), _rec("B", 6.5, "note_range"),
            _rec("C", None, "none")]
    lines = audit_ph_coverage(recs).summary().splitlines()
    idx = {}
    for i, line in enumerate(lines):
        for key in ("explicit pH stated", "of which structured field",
                    "of which note ranges", "NaCl stated"):
            if line.strip().startswith(key):
                idx[key] = i
    assert idx["explicit pH stated"] < idx["of which structured field"]
    assert idx["of which note ranges"] < idx["NaCl stated"]
    rep = audit_ph_coverage(recs)
    assert rep.n_records_discrete_ph + rep.n_records_range_ph == rep.n_with_explicit_ph
