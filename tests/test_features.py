"""Tests for the feature layer.

These guard the two things most likely to go wrong silently in a feature
pipeline: NaNs leaking into model input, and features that do not actually
respond to the variable they claim to encode. A feature that is constant
across the condition it is named for is worse than useless -- it looks
informative in a table and contributes nothing.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from speciamp.features import (
    ABLATION_SETS,
    ALL_FEATURES,
    FEATURE_BLOCKS,
    Condition,
    design_grid,
    feature_provenance,
    featurise,
    featurise_one,
)


def _c(**kw) -> Condition:
    base = {"peptide": "nisin_A", "pH": 5.5, "acid": "lactic",
            "acid_total_M": 0.05, "fraction_as_salt": 0.5,
            "target_group": "gram_positive"}
    base.update(kw)
    return Condition(**base)


@pytest.fixture(autouse=True)
def _silence_unverified_warning():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        yield


# ---------------------------------------------------------------------------
# Structure
# ---------------------------------------------------------------------------

def test_every_declared_feature_is_produced():
    """The block definitions and the actual output must not drift apart."""
    feats = featurise_one(_c())
    missing = set(ALL_FEATURES) - set(feats)
    assert not missing, f"declared but not produced: {sorted(missing)}"


def test_blocks_do_not_overlap():
    seen: set[str] = set()
    for block, names in FEATURE_BLOCKS.items():
        dup = seen & set(names)
        assert not dup, f"{block} duplicates {sorted(dup)}"
        seen |= set(names)


def test_ablation_sets_reference_real_features():
    """Every ablation row must be runnable; a typo here wastes a cluster job."""
    produced = set(featurise_one(_c()))
    for name, feats in ABLATION_SETS.items():
        missing = set(feats) - produced
        assert not missing, f"ablation set {name!r} references {sorted(missing)}"


def test_ablation_sets_are_nested_in_the_full_set():
    full = set(ABLATION_SETS["full_speciation_plus_interaction"])
    for name in ["peptide_only", "peptide_plus_pH", "full_speciation"]:
        assert set(ABLATION_SETS[name]) <= full | {
            "acid_undissoc_frac_ideal", "acid_undissoc_M_ideal"
        }


def test_featurise_returns_metadata_columns():
    df = featurise([_c(), _c(pH=6.5)])
    for col in ["peptide", "acid", "cation", "target_group"]:
        assert col in df.columns
    assert len(df) == 2


# ---------------------------------------------------------------------------
# No silent NaNs
# ---------------------------------------------------------------------------

def test_no_unexpected_nans_across_the_design_space():
    """Only pI (undefined for peptides with no zero crossing) and logp
    (unrecorded for inorganic acids) may be NaN."""
    conds = design_grid(
        ["nisin_A", "nisin_Z", "pediocin_PA1", "melittin"],
        ["lactic", "acetic", "citric"],
        [4.0, 5.0, 6.0, 7.0],
        [0.01, 0.1],
        salt_fractions=(0.0, 0.5, 1.0),
        cations=("Na", "Ca"),
    )
    df = featurise(conds)
    allowed = {"pep_isoelectric_point", "acid_logp"}
    nan_cols = {c for c in df.columns if df[c].isna().any()}
    assert nan_cols <= allowed, f"unexpected NaNs in {sorted(nan_cols - allowed)}"


def test_no_infinities():
    conds = design_grid(["nisin_A"], ["citric"], [2.0, 7.0, 12.0], [1e-4, 1.0])
    df = featurise(conds)
    num = df.select_dtypes(include=[np.number])
    assert not np.isinf(num.to_numpy()).any()


def test_absent_acid_yields_zeros_not_nans():
    """Peptide-only rows must stay usable: acid columns go to 0, not NaN."""
    feats = featurise_one(Condition(peptide="nisin_A", pH=6.0, acid=None))
    for key in ["acid_total_M", "acid_undissoc_M", "acid_free_anion_M",
                "acid_anionic_charge", "acid_complexed_M"]:
        assert feats[key] == 0.0


def test_epsilon_polylysine_featurises_without_crashing():
    """The declared-group polymer has no sequence; descriptors go NaN but the
    charge features must still be finite and large."""
    feats = featurise_one(_c(peptide="epsilon_polylysine_30"))
    assert np.isnan(feats["pep_gravy"])
    assert feats["pep_charge"] > 25
    assert np.isfinite(feats["pep_charge_density"])


# ---------------------------------------------------------------------------
# Features must respond to what they claim to encode
# ---------------------------------------------------------------------------

def test_undissociated_acid_falls_with_rising_pH():
    vals = [featurise_one(_c(pH=p))["acid_undissoc_M"] for p in [4.0, 5.0, 6.0, 7.0]]
    assert all(a > b for a, b in zip(vals, vals[1:], strict=False))


def test_peptide_charge_falls_with_rising_pH():
    vals = [featurise_one(_c(pH=p))["pep_charge"] for p in [4.0, 5.0, 6.0, 7.0]]
    assert all(a > b for a, b in zip(vals, vals[1:], strict=False))


def test_co_titration_is_captured_by_the_interaction_term():
    """The central mechanistic claim of the project.

    Both the permeant acid fraction and the peptide charge fall as pH rises,
    so their product must fall faster than either alone. If this were not so,
    the interaction block would add nothing over its marginals.
    """
    lo = featurise_one(_c(pH=4.5))
    hi = featurise_one(_c(pH=6.5))
    ratio_acid = lo["acid_undissoc_M"] / hi["acid_undissoc_M"]
    ratio_charge = lo["pep_charge"] / hi["pep_charge"]
    ratio_product = lo["undissoc_x_charge"] / hi["undissoc_x_charge"]
    assert ratio_product > ratio_acid
    assert ratio_product > ratio_charge


def test_surface_features_differ_from_bulk():
    """The Gouy-Chapman shift must actually move the interfacial quantities."""
    f = featurise_one(_c(pH=6.0, surface_potential_mV=-60.0))
    assert f["pH_surface"] < f["pH"]
    assert f["acid_undissoc_M_surface"] > f["acid_undissoc_M"]
    assert f["pep_charge_surface"] > f["pep_charge"]
    assert f["permeant_flux_proxy"] > 0


def test_zero_surface_potential_collapses_surface_onto_bulk():
    f = featurise_one(_c(surface_potential_mV=0.0))
    assert f["pH_surface"] == pytest.approx(f["pH"])
    assert f["permeant_flux_proxy"] == pytest.approx(0.0, abs=1e-12)


def test_divalent_cation_is_distinguished_from_monovalent():
    """H5: the model must be able to tell sodium lactate from calcium lactate.

    Same acid, same pH, same total concentration -- different cation. If these
    produced identical features the model could never reproduce the
    cation-driven effects reported in the nisin/lactate literature.
    """
    na = featurise_one(_c(cation="Na"))
    ca = featurise_one(_c(cation="Ca"))
    assert ca["cation_charge"] > na["cation_charge"]
    assert ca["divalent_cation_M"] > 0 and na["divalent_cation_M"] == 0
    assert ca["ionic_strength_M"] > na["ionic_strength_M"]
    assert ca["acid_complexed_M"] > na["acid_complexed_M"]
    assert ca["acid_free_anion_M"] < na["acid_free_anion_M"]


def test_ionic_strength_rises_with_added_salt():
    vals = [featurise_one(_c(nacl_M=s))["ionic_strength_M"] for s in [0.0, 0.1, 0.5]]
    assert vals[0] < vals[1] < vals[2]


def test_screening_feature_falls_with_ionic_strength():
    """H4: charge/sqrt(I) is the Debye-screened electrostatic driving force."""
    vals = [featurise_one(_c(nacl_M=s))["charge_over_sqrt_I"] for s in [0.05, 0.2, 0.5]]
    assert vals[0] > vals[1] > vals[2]


def test_activity_correction_feature_is_nonzero_and_negative():
    """Conditional pKa sits below the thermodynamic value at finite I."""
    f = featurise_one(_c(nacl_M=0.15))
    assert f["acid_pka1_shift"] < 0


def test_ideal_and_corrected_undissociated_acid_differ():
    """The naive-Henderson-Hasselbalch ablation row must not be identical to
    the corrected one, or the ablation is vacuous."""
    f = featurise_one(_c(nacl_M=0.15, pH=4.5))
    assert f["acid_undissoc_M"] != pytest.approx(f["acid_undissoc_M_ideal"], rel=1e-3)


def test_polyprotic_acid_has_more_protons_recorded():
    assert featurise_one(_c(acid="citric"))["acid_n_protons"] == 3.0
    assert featurise_one(_c(acid="acetic"))["acid_n_protons"] == 1.0


def test_target_group_one_hot_is_mutually_exclusive():
    for group, col in [("gram_positive", "target_gram_positive"),
                       ("gram_negative", "target_gram_negative"),
                       ("fungus", "target_fungus")]:
        f = featurise_one(_c(target_group=group))
        flags = [f["target_gram_positive"], f["target_gram_negative"],
                 f["target_fungus"]]
        assert sum(flags) == 1.0
        assert f[col] == 1.0
    f = featurise_one(_c(target_group="unknown"))
    assert (f["target_gram_positive"] + f["target_gram_negative"]
            + f["target_fungus"]) == 0.0


def test_nisin_A_and_Z_produce_different_features():
    """The single-residue control must survive featurisation."""
    a = featurise_one(_c(peptide="nisin_A"))
    z = featurise_one(_c(peptide="nisin_Z"))
    assert a["pep_n_his"] != z["pep_n_his"]
    assert a["pep_charge"] != z["pep_charge"]


# ---------------------------------------------------------------------------
# Grid and provenance
# ---------------------------------------------------------------------------

def test_design_grid_is_full_factorial():
    g = design_grid(["nisin_A", "nisin_Z"], ["lactic", "acetic"],
                    [4.5, 5.5, 6.5], [0.01, 0.05],
                    salt_fractions=(0.0, 1.0), cations=("Na",),
                    nacl_M=(0.1,), temperature_K=(298.15,))
    assert len(g) == 2 * 2 * 3 * 2 * 2


def test_feature_provenance_covers_every_feature():
    prov = feature_provenance()
    assert set(prov["feature"]) == set(ALL_FEATURES)
    assert prov["hypothesis"].notna().all()


def test_provenance_marks_the_mechanistic_terms():
    prov = feature_provenance().set_index("feature")
    assert prov.loc["charge_x_free_anion", "hypothesis"].startswith("H1")
    assert prov.loc["undissoc_x_charge", "hypothesis"].startswith("H2")
    assert prov.loc["permeant_flux_proxy", "hypothesis"].startswith("H3")
    assert prov.loc["charge_over_sqrt_I", "hypothesis"].startswith("H4")
    assert prov.loc["divalent_cation_M", "hypothesis"].startswith("H5")


def test_unverified_sequences_raise_a_warning():
    """Still loud for peptides Gate 1 has not confirmed.

    nisin_A is now verified against UniProt, so the warning must NOT fire for
    it; lacticin_3147_A1 has no accession and still must trigger it.
    """
    from speciamp.peptide.library import get_peptide

    assert get_peptide("nisin_A").sequence_verified
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        featurise([_c(peptide="nisin_A")], warn_unverified=True)
    assert not any("NOT been verified" in str(w.message) for w in caught)

    assert not get_peptide("lacticin_3147_A1").sequence_verified
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        featurise([_c(peptide="lacticin_3147_A1")], warn_unverified=True)
    assert any("NOT been verified" in str(w.message) for w in caught)


def test_featurise_is_deterministic():
    a = featurise([_c(), _c(pH=6.0)])
    b = featurise([_c(), _c(pH=6.0)])
    pd.testing.assert_frame_equal(a, b)


# ---------------------------------------------------------------------------
# Ablation design integrity
# ---------------------------------------------------------------------------

def test_headline_ablation_pair_is_feature_count_matched():
    """acid_naive and acid_corrected must differ ONLY in the chemistry.

    An earlier design bundled peptide-charge and environment blocks into the
    'full speciation' arm, so the headline comparison silently tested three
    things at once and reported a ~30% improvement on a null target. Matching
    the feature count and base is what makes the comparison interpretable.
    """
    from speciamp.features import ABLATION_SETS, ACID_CORRECTED, ACID_NAIVE

    naive = ABLATION_SETS["acid_naive"]
    corrected = ABLATION_SETS["acid_corrected"]
    assert len(naive) == len(corrected)
    assert len(ACID_NAIVE) == len(ACID_CORRECTED)

    # The only columns that differ between the two arms are the undissociated
    # acid quantities. Note acid_total_M appears in both ACID_* tuples and is
    # therefore shared, not differing.
    differing = set(naive) ^ set(corrected)
    assert differing == set(ACID_NAIVE) ^ set(ACID_CORRECTED)
    assert all("undissoc" in f for f in differing)
    assert differing == {
        "acid_undissoc_M", "acid_undissoc_M_ideal",
        "acid_undissoc_frac", "acid_undissoc_frac_ideal",
    }

    # Everything else is common to both arms, so nothing but the chemistry
    # can explain a performance difference.
    shared = set(naive) & set(corrected)
    assert shared == set(naive) - set(ACID_NAIVE) | {"acid_total_M"}
    assert "acid_total_M" in shared


def test_naive_and_corrected_arms_share_the_same_base():
    from speciamp.features import ABLATION_SETS
    base_n = set(ABLATION_SETS["acid_naive"]) - set(ABLATION_SETS["acid_corrected"])
    base_c = set(ABLATION_SETS["acid_corrected"]) - set(ABLATION_SETS["acid_naive"])
    assert len(base_n) == len(base_c) == 2


def test_peptide_charge_no_acid_contains_no_acid_features():
    """The no-acid control must genuinely contain no acid information."""
    from speciamp.features import ABLATION_SETS
    for f in ABLATION_SETS["peptide_charge_no_acid"]:
        assert not f.startswith("acid_"), f
        assert "undissoc" not in f, f


def test_declared_comparisons_reference_existing_sets():
    from speciamp.features import ABLATION_COMPARISONS, ABLATION_SETS
    for _title, a, b, _note in ABLATION_COMPARISONS:
        assert a in ABLATION_SETS, a
        assert b in ABLATION_SETS, b
