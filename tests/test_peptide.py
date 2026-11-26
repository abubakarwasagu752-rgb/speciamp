"""Validation of peptide ionization against literature values and physics.

Where a published number exists (nisin's net charge and isoelectric point,
clavanin A's acid optimum) the test pins to it. Where none does, the test pins
to a structural invariant that must hold for any correct implementation
(monotonicity of charge in pH, non-contribution of bridged cysteines,
conservation under the nisin A/Z single-residue substitution).
"""

from __future__ import annotations

import numpy as np
import pytest

from speciamp.peptide.ionization import (
    PKA_SCALES,
    Peptide,
    charge_buffering,
    charge_density,
    gravy,
    hydrophobic_moment,
    interfacial_hydrophobicity,
    interfacial_pH,
    isoelectric_point,
    net_charge,
    surface_potential_from_charge,
    titration_curve,
)
from speciamp.peptide.library import PEPTIDES, get_peptide, list_peptides, unverified

# ---------------------------------------------------------------------------
# Literature anchors
# ---------------------------------------------------------------------------

def test_nisin_net_charge_near_plus_three_at_neutral_pH():
    """Nisin is consistently described as carrying ~+3 at neutral pH."""
    z = net_charge(get_peptide("nisin_A"), 7.0)
    assert 2.5 <= z <= 4.0, f"nisin A net charge {z:.2f} outside literature range"


def test_nisin_isoelectric_point_above_8_5():
    """Reported pI of nisin is above 8.5, which is why it is cationic at
    food pH values."""
    assert isoelectric_point(get_peptide("nisin_A")) > 8.5


def test_nisin_is_cationic_across_the_entire_food_pH_window():
    pep = get_peptide("nisin_A")
    for ph in np.linspace(3.0, 8.0, 21):
        assert net_charge(pep, float(ph)) > 0


def test_nisin_A_more_pH_responsive_than_nisin_Z():
    """A/Z differ only at residue 27 (His vs Asn).

    Removing one titratable histidine must reduce the charge swing across the
    food pH window. This single-substitution pair is the cleanest internal
    control in the whole library.
    """
    a, z = get_peptide("nisin_A"), get_peptide("nisin_Z")
    assert len(a.sequence) == len(z.sequence)
    diffs = [i for i, (x, y) in enumerate(zip(a.sequence, z.sequence,
                                               strict=True)) if x != y]
    assert diffs == [26], f"A/Z should differ only at index 26, got {diffs}"
    assert a.sequence[26] == "H" and z.sequence[26] == "N"

    swing_a = net_charge(a, 4.5) - net_charge(a, 7.0)
    swing_z = net_charge(z, 4.5) - net_charge(z, 7.0)
    assert swing_a > swing_z


def test_clavanin_has_the_largest_charge_switch():
    """Clavanin A's four histidines make it the canonical acid-optimum AMP.

    Its charge swing across pH 7 -> 4.5 should exceed every other
    sequence-defined peptide in the library.
    """
    def swing(p):
        return net_charge(p, 4.5) - net_charge(p, 7.0)

    clav = swing(get_peptide("clavanin_A"))
    others = [
        swing(p) for n, p in PEPTIDES.items()
        if n != "clavanin_A" and p.sequence
    ]
    assert clav > max(others)


def test_histidine_free_peptides_are_pH_insensitive_across_the_food_window():
    """Melittin and indolicidin have no His, Asp or Glu, so their charge is
    essentially flat across food-relevant pH.

    The window stops at 7.0 deliberately. Above it the alpha-amino terminus
    (pKa ~8.0) starts to titrate and every peptide becomes pH-sensitive; that
    is real physics, not a defect, but it is outside the range this model
    targets.
    """
    for name in ["melittin", "indolicidin"]:
        p = get_peptide(name)
        assert p.sequence.count("H") == 0
        swing = abs(net_charge(p, 4.0) - net_charge(p, 7.0))
        assert swing < 0.2, f"{name} swing {swing:.3f} unexpectedly large"


def test_charge_swing_tracks_histidine_count():
    """Across the library, more histidines means a bigger pH 7 -> 5 swing.

    Tested as a rank correlation rather than a threshold, because length and
    acidic-residue content also contribute.
    """
    from scipy.stats import spearmanr

    his, swing = [], []
    for p in PEPTIDES.values():
        if not p.sequence:
            continue
        his.append(p.sequence.count("H"))
        swing.append(net_charge(p, 5.0) - net_charge(p, 7.0))
    rho, _ = spearmanr(his, swing)
    assert rho > 0.6, f"His/charge-swing correlation only rho={rho:.2f}"


# ---------------------------------------------------------------------------
# Structural invariants
# ---------------------------------------------------------------------------

def test_net_charge_is_monotonically_decreasing_in_pH():
    """Every ionizable group deprotonates with rising pH, so Z must fall."""
    grid = np.linspace(1.0, 13.0, 241)
    for p in PEPTIDES.values():
        z = net_charge(p, grid)
        assert np.all(np.diff(z) <= 1e-12), f"{p.name} charge not monotonic"


def test_blocked_cysteines_do_not_ionize():
    """Thioether-bridged Cys has no free thiol and must not titrate.

    Compared against the same sequence with the bridges removed: the unbridged
    form picks up anionic character above the Cys pKa.
    """
    nisin = get_peptide("nisin_A")
    unbridged = Peptide(name="x", sequence=nisin.sequence)
    # Above the thiol pKa the unbridged form carries five extra negative
    # charges, so the bridged (correct) form is the less negative of the two.
    assert net_charge(nisin, 11.0) - net_charge(unbridged, 11.0) > 4.0
    assert net_charge(nisin, 9.5) > net_charge(unbridged, 9.5)
    # Far below the Cys pKa (8.55) the two converge: each thiol is only
    # ~3e-4 deprotonated at pH 5, so five of them account for ~1.4e-3 charge.
    assert net_charge(nisin, 5.0) == pytest.approx(
        net_charge(unbridged, 5.0), abs=2e-3
    )
    # ...and the residual shrinks by a decade for each pH unit lower
    gap_5 = net_charge(nisin, 5.0) - net_charge(unbridged, 5.0)
    gap_4 = net_charge(nisin, 4.0) - net_charge(unbridged, 4.0)
    assert gap_4 < gap_5


def test_amidation_removes_one_negative_charge():
    free = Peptide(name="f", sequence="GIGKFLHSAKK")
    amid = Peptide(name="a", sequence="GIGKFLHSAKK", c_term_amidated=True)
    assert net_charge(amid, 7.0) - net_charge(free, 7.0) == pytest.approx(1.0, abs=0.01)


def test_n_terminal_blocking_removes_one_positive_charge():
    free = Peptide(name="f", sequence="GIGKFLHSAKK")
    blocked = Peptide(name="b", sequence="GIGKFLHSAKK", n_term_blocked=True)
    assert net_charge(free, 5.0) - net_charge(blocked, 5.0) == pytest.approx(1.0, abs=0.05)


def test_charge_approaches_group_count_limits():
    """At extreme pH the charge saturates at the total cationic/anionic counts."""
    p = Peptide(name="t", sequence="KKKEEE")
    # pH 0: 3 Lys + N-term protonated, carboxyls neutral => about +4
    assert net_charge(p, 0.0) == pytest.approx(4.0, abs=0.05)
    # pH 14: everything deprotonated => 3 Glu + C-term => about -4
    assert net_charge(p, 14.0) == pytest.approx(-4.0, abs=0.05)


def test_isoelectric_point_is_the_charge_zero_crossing():
    for p in PEPTIDES.values():
        pi = isoelectric_point(p)
        if np.isnan(pi):
            continue
        assert abs(net_charge(p, pi)) < 1e-5


def test_isoelectric_point_is_nan_when_no_zero_crossing_exists():
    """Clavanin A is amidated with no acidic residues, so it never reaches
    zero charge in water. NaN is the honest answer, not a spurious root."""
    assert np.isnan(isoelectric_point(get_peptide("clavanin_A")))


def test_charge_buffering_peaks_near_histidine_pka():
    """-dZ/dpH for a His-rich peptide is maximal close to the His pKa."""
    clav = get_peptide("clavanin_A")
    pka_his = PKA_SCALES["thurlkill"]["H"]
    grid = np.linspace(4.0, 9.0, 101)
    buf = np.array([charge_buffering(clav, float(x)) for x in grid])
    assert abs(grid[buf.argmax()] - pka_his) < 0.5


# ---------------------------------------------------------------------------
# epsilon-poly-L-lysine: the case standard calculators get wrong
# ---------------------------------------------------------------------------

def test_epsilon_polylysine_is_strongly_cationic():
    pl = get_peptide("epsilon_polylysine_30")
    assert net_charge(pl, 7.0) > 25


def test_epsilon_polylysine_differs_from_naive_poly_K_treatment():
    """The headline correctness check for this peptide.

    Treating epsilon-PL as a 30-mer of standard lysine assigns the side-chain
    pKa (10.5) to groups that are actually free alpha-amino groups (pKa ~9.0),
    and wrongly leaves 29 epsilon-amino groups titratable even though the
    polymerisation consumed them. The two models must disagree substantially
    in the pH region where it matters.
    """
    correct = get_peptide("epsilon_polylysine_30")
    naive = Peptide(name="naive", sequence="K" * 30)
    z_correct = net_charge(correct, 9.5)
    z_naive = net_charge(naive, 9.5)
    assert abs(z_correct - z_naive) > 5.0, (
        f"expected a large discrepancy, got {z_correct:.2f} vs {z_naive:.2f}"
    )


def test_epsilon_polylysine_sequence_descriptors_are_nan():
    """Sequence-based descriptors are undefined for a declared-group polymer."""
    pl = get_peptide("epsilon_polylysine_30")
    assert np.isnan(hydrophobic_moment(pl))
    assert np.isnan(gravy(pl))


def test_polymer_length_uses_explicit_residue_count():
    assert get_peptide("epsilon_polylysine_30").length == 30


# ---------------------------------------------------------------------------
# Hydrophobicity descriptors
# ---------------------------------------------------------------------------

def test_hydrophobic_moment_of_ideal_amphipathic_helix_is_high():
    """A designed (LK)n amphipathic helix should score near the top."""
    ideal = Peptide(name="LKLK", sequence="LKKLLKLLKKLLKLLKKL")
    assert hydrophobic_moment(ideal) > 0.45


def test_hydrophobic_moment_of_homopolymer_is_low():
    """A poly-Ala stretch has no amphipathic periodicity."""
    assert hydrophobic_moment(Peptide(name="polyA", sequence="A" * 18)) < 0.1


def test_beta_sheet_angle_differs_from_helix_angle():
    p = get_peptide("pediocin_PA1")
    assert hydrophobic_moment(p, 100.0) != hydrophobic_moment(p, 180.0)


def test_gravy_sign_matches_intuition():
    assert gravy(Peptide(name="h", sequence="IIIVVVLLL")) > 2.0
    assert gravy(Peptide(name="p", sequence="KKKRRRDDD")) < -2.0


def test_interfacial_hydrophobicity_favours_tryptophan():
    """Wimley-White makes Trp strongly interface-seeking (negative dG)."""
    assert interfacial_hydrophobicity(Peptide(name="w", sequence="WWWWW")) < -8.0
    assert interfacial_hydrophobicity(Peptide(name="e", sequence="EEEEE")) > 8.0


# ---------------------------------------------------------------------------
# Interfacial electrostatics
# ---------------------------------------------------------------------------

def test_anionic_surface_lowers_local_pH():
    """A negative membrane potential concentrates protons at the surface."""
    assert interfacial_pH(7.0, -60.0) < 7.0
    assert interfacial_pH(7.0, 0.0) == pytest.approx(7.0)
    assert interfacial_pH(7.0, +60.0) > 7.0


def test_interfacial_pH_shift_magnitude_is_about_one_unit_at_60mV():
    """e*psi/2.303kT with psi = -59.16 mV is exactly -1 pH unit at 25 degC."""
    assert interfacial_pH(7.0, -59.16) == pytest.approx(6.0, abs=0.01)


def test_ionic_screening_reduces_surface_potential():
    """Raising ionic strength flattens the Gouy-Chapman potential.

    This is the mechanistic route for the salt antagonism reported throughout
    the AMP literature, and it must be separable from acid speciation.
    """
    sigma = -0.02  # C/m2, typical anionic bacterial membrane
    low = abs(surface_potential_from_charge(sigma, 0.01))
    high = abs(surface_potential_from_charge(sigma, 0.5))
    assert low > high


# ---------------------------------------------------------------------------
# Library hygiene
# ---------------------------------------------------------------------------

def test_library_sequences_are_standard_amino_acids_only():
    for p in PEPTIDES.values():
        assert set(p.sequence) <= set("ACDEFGHIKLMNPQRSTVWY")


def test_blocked_cys_indices_point_at_cysteines():
    for p in PEPTIDES.values():
        for i in p.blocked_cys:
            assert p.sequence[i] == "C", f"{p.name}: index {i} is not C"


def test_invalid_sequence_letters_rejected():
    with pytest.raises(ValueError, match="non-standard letters"):
        Peptide(name="bad", sequence="ACDEFXZ")


def test_blocked_cys_on_non_cysteine_rejected():
    with pytest.raises(ValueError, match="not C"):
        Peptide(name="bad", sequence="AAAA", blocked_cys=(0,))


def test_unknown_pka_scale_rejected():
    with pytest.raises(ValueError, match="unknown pKa scale"):
        net_charge(get_peptide("nisin_A"), 7.0, scale="nonsense")


def test_all_pka_scales_agree_on_sign_for_strongly_cationic_peptides():
    """Scale choice shifts magnitudes but must not flip the sign of a clearly
    cationic peptide; otherwise the scale is a confound, not a hyperparameter."""
    for name in ["nisin_A", "lactoferricin_B", "buforin_II"]:
        p = get_peptide(name)
        charges = [net_charge(p, 6.0, scale=s) for s in PKA_SCALES]
        assert all(c > 0 for c in charges)


def test_verified_sequences_are_the_ones_gate_1_confirmed():
    """Gate 1 (scripts/verify_sequences.py) confirmed 9 of 17 against UniProt.

    Each was found as a contiguous substring of its precursor entry, i.e. the
    mature peptide after leader cleavage. The rest are still unverified and the
    feature pipeline warns about them: five have no UniProt accession and need
    manual checking against their primary reference, one is a declared-group
    polymer with no sequence, and two had their accessions corrected after Gate
    1 flagged them.
    """
    confirmed = {
        "LL37", "indolicidin", "leucocin_A", "magainin_2", "melittin",
        "microcin_J25", "nisin_A", "nisin_Z", "pediocin_PA1",
    }
    still_open = set(list_peptides()) - confirmed
    assert set(unverified()) == still_open
    for name in confirmed:
        assert get_peptide(name).sequence_verified


def test_corrected_accessions_are_recorded():
    """Gate 1 reported position-1 mismatches for clavanin A and enterocin A.

    Both turned out to be wrong ACCESSIONS, not wrong sequences: P81175 is a
    different Styela clava protein, and enterocin A is Q47784 (BactiBase
    BAC088), not Q47765. The sequences were confirmed against their primary
    references and left unchanged.
    """
    clav = get_peptide("clavanin_A")
    assert clav.uniprot == "P80710"
    assert clav.sequence == "VFQFLGKIIHHVGNFVHGFSHVF"
    assert len(clav.sequence) == 23
    assert clav.c_term_amidated
    assert clav.sequence.count("H") == 4

    ent = get_peptide("enterocin_A")
    assert ent.uniprot == "Q47784"
    assert "P81175" not in clav.source or "corrected" in clav.source


def test_titration_curve_shape():
    grid, z = titration_curve(get_peptide("nisin_A"))
    assert grid.shape == z.shape
    assert z[0] > z[-1]


def test_charge_density_is_charge_over_length():
    p = get_peptide("nisin_A")
    assert charge_density(p, 6.0) == pytest.approx(net_charge(p, 6.0) / p.length)
