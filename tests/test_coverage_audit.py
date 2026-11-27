"""Guard: pH coverage must be counted from explicit pH only.

A medium-inferred pH is a nominal number attached to a medium name, not a
measurement. Counting it as pH variation inflates both the multi-pH peptide
count and the interquartile spread, and audit_ph_coverage's verdict thresholds
then fire on the inflated figures -- which is how a corpus with no usable pH
signal can be reported as usable. That is the bug these tests pin.
"""

from __future__ import annotations

from speciamp.data.dbaasp import ActivityRecord, audit_ph_coverage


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
