"""Tests for DBAASP parsing, unit conversion and the pH-coverage audit.

Network calls are never made here. The parsing layer is pure and must stay
that way, because it is the part that silently corrupts a dataset when wrong.
"""

from __future__ import annotations

import pytest

from speciamp.data.dbaasp import (
    ActivityRecord,
    _parse_numeric,
    audit_ph_coverage,
    classify_target,
    extract_activities,
    infer_ph_from_medium,
    is_censored,
    iu_per_ml_to_mg_per_L,
    parse_ph,
    parse_salt,
    to_mg_per_L,
    to_molar,
)

# ---------------------------------------------------------------------------
# Unit conversion
# ---------------------------------------------------------------------------

def test_molar_units_convert():
    assert to_molar(5.0, "uM", None) == pytest.approx(5e-6)
    assert to_molar(2.0, "mM", None) == pytest.approx(2e-3)
    assert to_molar(100.0, "nM", None) == pytest.approx(1e-7)


def test_mass_to_molar_requires_molecular_weight():
    """Refusing to guess a MW is deliberate: an invented one corrupts every
    downstream coefficient."""
    assert to_molar(32.0, "ug/ml", None) is None
    got = to_molar(32.0, "ug/ml", 3354.0)  # nisin MW
    assert got == pytest.approx(32e-3 / 3354.0)


def test_mass_units_convert_to_mg_per_L():
    assert to_mg_per_L(1.0, "ug/ml", None) == pytest.approx(1.0)
    assert to_mg_per_L(1.0, "mg/ml", None) == pytest.approx(1000.0)
    assert to_mg_per_L(1.0, "mg/L", None) == pytest.approx(1.0)


def test_molar_to_mass_roundtrip():
    mw = 3354.0
    mg_l = to_mg_per_L(10.0, "uM", mw)
    back = to_molar(mg_l / 1000.0, "mg/ml", mw)
    assert back == pytest.approx(10e-6, rel=1e-9)


def test_unknown_unit_returns_none():
    assert to_molar(1.0, "furlongs", 100.0) is None
    assert to_mg_per_L(1.0, "furlongs", 100.0) is None


def test_nisin_iu_conversion_matches_jecfa_specification():
    """JECFA: purified nisin is 40 000 IU per mg, so 40 IU/mL = 1 mg/L."""
    assert iu_per_ml_to_mg_per_L(40.0) == pytest.approx(1.0)
    assert iu_per_ml_to_mg_per_L(1000.0) == pytest.approx(25.0)


def test_activity_units_are_not_silently_converted():
    """IU/mL depends on preparation purity and must not be coerced blindly."""
    assert to_mg_per_L(100.0, "IU/ml", 3354.0) is None


# ---------------------------------------------------------------------------
# Numeric parsing
# ---------------------------------------------------------------------------

def test_parse_plain_number():
    assert _parse_numeric("4") == 4.0
    assert _parse_numeric("12.5") == 12.5


def test_parse_range_uses_geometric_mean():
    """Two-fold dilution series are log-spaced, so the geometric mean is the
    correct centre of a reported range."""
    assert _parse_numeric("8-16") == pytest.approx((8 * 16) ** 0.5)
    assert _parse_numeric("12.5-25") == pytest.approx((12.5 * 25) ** 0.5)


def test_parse_censored_values_returns_the_bound():
    assert _parse_numeric(">128") == 128.0
    assert _parse_numeric("<0.5") == 0.5


def test_censoring_is_detected():
    assert is_censored(">128") == "right"
    assert is_censored("<0.5") == "left"
    assert is_censored("64") == "exact"
    assert is_censored("≥256") == "right"


def test_unparseable_returns_none():
    assert _parse_numeric("not reported") is None
    assert _parse_numeric("") is None


# ---------------------------------------------------------------------------
# pH extraction
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("text,expected", [
    ("MIC determined at pH 5.5", 5.5),
    ("broth, pH=7.2", 7.2),
    ("pH: 6", 6.0),
    ("assay performed at PH 4.8 and 37C", 4.8),
])
def test_explicit_ph_is_extracted(text, expected):
    ph, is_range = parse_ph(text)
    assert ph == pytest.approx(expected)
    assert not is_range


def test_ph_range_collapses_to_midpoint():
    ph, is_range = parse_ph("tested over pH 5.0-7.0")
    assert ph == pytest.approx(6.0)
    assert is_range


def test_no_ph_returns_none():
    assert parse_ph("Mueller Hinton broth, 37C") == (None, False)
    assert parse_ph(None) == (None, False)
    assert parse_ph("") == (None, False)


def test_implausible_ph_rejected():
    """A 'pH 99' typo must not enter the dataset."""
    assert parse_ph("pH 99")[0] is None


def test_medium_inference_for_standard_broths():
    assert infer_ph_from_medium("Mueller Hinton Broth") == pytest.approx(7.3)
    assert infer_ph_from_medium("BHI") == pytest.approx(7.4)
    assert infer_ph_from_medium("MRS broth") == pytest.approx(6.2)
    assert infer_ph_from_medium("some unlisted medium") is None
    assert infer_ph_from_medium(None) is None


def test_mrs_is_acidic_relative_to_mueller_hinton():
    """MRS is deliberately acidic for lactobacilli; conflating it with MHB
    would inject a spurious pH signal."""
    assert infer_ph_from_medium("MRS") < infer_ph_from_medium("MHB")


# ---------------------------------------------------------------------------
# Salt extraction
# ---------------------------------------------------------------------------

def test_salt_parsed_in_millimolar():
    assert parse_salt("supplemented with 150 mM NaCl") == pytest.approx(0.15)


def test_salt_parsed_as_percent_weight_volume():
    got = parse_salt("0.9% NaCl")
    assert got == pytest.approx(0.9 * 10 / 58.44, rel=1e-6)


def test_no_salt_returns_none():
    assert parse_salt("Mueller Hinton broth") is None


# ---------------------------------------------------------------------------
# Target classification
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("species,group", [
    ("Listeria monocytogenes", "gram_positive"),
    ("Staphylococcus aureus ATCC 25923", "gram_positive"),
    ("Escherichia coli O157:H7", "gram_negative"),
    ("Salmonella enterica", "gram_negative"),
    ("Candida albicans", "fungus"),
    ("Zygosaccharomyces bailii", "fungus"),
    ("Unclassified organism", "unknown"),
    (None, "unknown"),
])
def test_target_classification(species, group):
    assert classify_target(species) == group


# ---------------------------------------------------------------------------
# Record extraction from an API-shaped payload
# ---------------------------------------------------------------------------

def _payload():
    return {
        "id": 123,
        "name": "test peptide",
        "sequence": "GIGKFLHSAKKFGKAFVGEIMNS",
        "targetActivities": [
            {"targetSpecies": "Listeria monocytogenes", "concentration": "8",
             "unit": "ug/ml", "activityMeasureGroup": "MIC",
             "medium": "Mueller Hinton Broth"},
            {"targetSpecies": "Escherichia coli", "concentration": "16-32",
             "unit": "uM", "activityMeasureGroup": "MIC",
             "medium": "broth at pH 5.5 with 150 mM NaCl"},
            {"targetSpecies": "Candida albicans", "concentration": None,
             "unit": "uM", "activityMeasureGroup": "MIC"},
        ],
    }


def test_extract_activities_flattens_records():
    recs = extract_activities(_payload())
    assert len(recs) == 2  # the None-concentration row is dropped
    assert {r.target_group for r in recs} == {"gram_positive", "gram_negative"}


def test_extract_activities_captures_conditions():
    recs = extract_activities(_payload())
    ec = next(r for r in recs if r.target_group == "gram_negative")
    assert ec.ph == pytest.approx(5.5)
    assert ec.ph_source == "note_discrete", (
        "a pH found in a note is note-derived, not a curator-entered "
        "assay condition; see parse_structured_ph"
    )
    assert ec.nacl_M == pytest.approx(0.15)
    assert ec.value == pytest.approx((16 * 32) ** 0.5)


def test_extract_activities_infers_medium_ph():
    recs = extract_activities(_payload())
    lm = next(r for r in recs if r.target_group == "gram_positive")
    assert lm.ph == pytest.approx(7.3)
    assert lm.ph_source == "medium_inferred"
    assert not lm.has_explicit_ph


def test_extraction_survives_missing_fields():
    assert extract_activities({"id": 1}) == []
    assert extract_activities({"id": 1, "targetActivities": None}) == []


# ---------------------------------------------------------------------------
# The coverage audit -- the gate on the whole modelling strategy
# ---------------------------------------------------------------------------

def _rec(seq: str, ph: float | None, source: str = "structured") -> ActivityRecord:
    return ActivityRecord(
        peptide_id=seq, peptide_name=seq, sequence=seq,
        target_species="Listeria monocytogenes", target_group="gram_positive",
        value=8.0, unit="ug/ml", measure="MIC", ph=ph, ph_source=source,
    )


def test_audit_flags_insufficient_ph_variation():
    """The realistic case: everything measured in standard broth near pH 7.3.

    The audit must refuse to bless a supervised pH model here.
    """
    recs = [_rec(f"PEP{i}", 7.3, "medium_inferred") for i in range(200)]
    rep = audit_ph_coverage(recs)
    assert rep.n_peptides_with_multiple_ph == 0
    assert rep.verdict.startswith("INSUFFICIENT")
    assert "CANNOT learn pH dependence" in rep.verdict


def test_audit_flags_usable_ph_variation():
    recs = []
    for i in range(50):
        for ph in (4.5, 5.5, 6.5, 7.5):
            recs.append(_rec(f"PEP{i}", ph))
    rep = audit_ph_coverage(recs)
    assert rep.n_peptides_with_multiple_ph == 50
    assert rep.verdict.startswith("USABLE")


def test_audit_flags_marginal_case():
    recs = [_rec(f"PEP{i}", 7.3) for i in range(100)]
    for i in range(12):
        recs.append(_rec(f"PEP{i}", 5.5))
    rep = audit_ph_coverage(recs)
    assert rep.verdict.startswith("MARGINAL")


def test_audit_handles_empty_corpus():
    rep = audit_ph_coverage([])
    assert rep.n_records == 0
    assert "No records" in rep.verdict


def test_audit_counts_ph_sources_separately():
    recs = ([_rec(f"A{i}", 5.5, "structured") for i in range(10)]
            + [_rec(f"B{i}", 7.3, "medium_inferred") for i in range(20)]
            + [_rec(f"C{i}", None, "none") for i in range(5)])
    rep = audit_ph_coverage(recs)
    assert rep.n_with_explicit_ph == 10
    assert rep.n_with_inferred_ph == 20
    assert rep.n_without_any_ph == 5
    assert rep.n_records == 35


def test_audit_summary_renders():
    rep = audit_ph_coverage([_rec("A", 5.5), _rec("A", 6.5),
                             _rec("B", 7.3), _rec("B", 4.0)])
    text = rep.summary()
    assert "pH-coverage audit" in text
    assert "VERDICT" in text



# ---------------------------------------------------------------------------
# DBAASP v3 API surface
# ---------------------------------------------------------------------------

def test_api_base_points_at_the_v3_peptides_endpoint():
    """The old /api/v1 path returned HTML, which the client then tried to parse
    as JSON and reported as 'Expecting value: line 1 column 1 (char 0)'.

    The keyless v3/v4 API lives at /peptides.
    """
    from speciamp.data.dbaasp import DBAASP_HEADERS, DBAASP_PEPTIDES

    assert DBAASP_PEPTIDES == "https://dbaasp.org/peptides"
    assert "api/v1" not in DBAASP_PEPTIDES
    assert DBAASP_HEADERS["Accept"] == "application/json"


def test_client_exposes_search_and_detail_separately():
    """Activity data lives on the per-peptide endpoint, not the search listing,
    so both calls are needed to build the dataset."""
    from speciamp.data.dbaasp import DBAASPClient

    for method in ("search", "get_peptide", "iter_peptides"):
        assert callable(getattr(DBAASPClient, method))


def test_search_unwraps_common_envelope_shapes(tmp_path, monkeypatch):
    """The API has returned bare lists and several dict envelopes across
    versions; the client must handle both without a schema guess."""
    from speciamp.data.dbaasp import DBAASPClient

    client = DBAASPClient(cache_dir=tmp_path, use_cache=False)
    for payload, expected in [
        ([{"id": 1}], 1),
        ({"data": [{"id": 1}, {"id": 2}]}, 2),
        ({"content": [{"id": 1}]}, 1),
        ({"results": [{"id": 1}]}, 1),
        ({"unexpected": "shape"}, 0),
        (None, 0),
    ]:
        monkeypatch.setattr(client, "_request",
                            lambda *a, _p=payload, **k: _p)
        assert len(client.search()) == expected


def test_get_peptide_strips_non_digits_from_id(tmp_path, monkeypatch):
    from speciamp.data.dbaasp import DBAASPClient

    client = DBAASPClient(cache_dir=tmp_path, use_cache=False)
    seen = {}

    def fake(url, params=None):
        seen["url"] = url
        return {"id": 123}

    monkeypatch.setattr(client, "_request", fake)
    client.get_peptide("DBAASP:123")
    assert seen["url"].endswith("/123")


def test_get_peptide_rejects_an_id_with_no_digits(tmp_path):
    from speciamp.data.dbaasp import DBAASPClient

    client = DBAASPClient(cache_dir=tmp_path, use_cache=False)
    assert client.get_peptide("not-an-id") is None
