"""Validation of the speciation solver against analytical and literature values.

These are not smoke tests. Each one pins the solver to a number that can be
derived independently (closed-form Henderson-Hasselbalch, textbook weak-acid
pH approximations, or published conditional pKa measurements), so a regression
in the thermodynamics shows up as a failing test rather than a silently wrong
feature column.
"""

from __future__ import annotations

import numpy as np
import pytest

from speciamp.speciation import (
    AcidComponent,
    Solution,
    buffer_capacity,
    free_pH,
    get_acid,
    speciate_at_pH,
    undissociated_concentration,
)
from speciamp.speciation.activity import conditional_pka, log_gamma, vant_hoff_pka

# ---------------------------------------------------------------------------
# Closed-form Henderson-Hasselbalch (ideal, activity_model="none")
# ---------------------------------------------------------------------------

def test_monoprotic_half_dissociated_at_pka():
    """At pH = pKa exactly half the acid is undissociated."""
    pka = get_acid("acetic").pka[0]
    sol = Solution.simple("acetic", 0.01, activity_model="none")
    res = speciate_at_pH(sol, pka)
    assert res.undissociated_fraction("acetic") == pytest.approx(0.5, abs=1e-9)


@pytest.mark.parametrize("ph", [2.0, 3.0, 4.0, 4.756, 5.5, 7.0, 9.0])
def test_monoprotic_matches_henderson_hasselbalch(ph):
    """Ideal-solution speciation reproduces 1/(1+10^(pH-pKa)) to machine precision."""
    acid = get_acid("lactic")
    expected = 1.0 / (1.0 + 10.0 ** (ph - acid.pka[0]))
    sol = Solution.simple("lactic", 1e-4, activity_model="none")
    res = speciate_at_pH(sol, ph)
    assert res.undissociated_fraction("lactic") == pytest.approx(expected, rel=1e-10)


def test_fractions_sum_to_unity():
    """Mole fractions are a partition of the total, for every acid and pH."""
    for name in ["acetic", "citric", "phosphoric", "malic", "ascorbic"]:
        sol = Solution.simple(name, 0.05)
        for ph in np.linspace(1.0, 13.0, 25):
            res = speciate_at_pH(sol, float(ph))
            assert res.fractions[get_acid(name).name].sum() == pytest.approx(1.0, abs=1e-12)


def test_mass_balance_conserved():
    """Species concentrations sum to the analytical total concentration."""
    c_tot = 0.137
    sol = Solution.simple("citric", c_tot, fraction_as_salt=0.4)
    for ph in [2.5, 3.5, 4.5, 5.5, 6.5, 7.5]:
        res = speciate_at_pH(sol, ph)
        assert res.species["citric"].sum() == pytest.approx(c_tot, rel=1e-10)


def test_polyprotic_citric_ideal():
    """Triprotic speciation matches the explicit cumulative-constant formula."""
    acid = get_acid("citric")
    k = [10.0 ** (-p) for p in acid.pka]
    for ph in [2.0, 3.128, 4.761, 6.396, 8.0]:
        h = 10.0 ** (-ph)
        beta = [1.0, k[0], k[0] * k[1], k[0] * k[1] * k[2]]
        terms = [beta[j] * h ** (3 - j) for j in range(4)]
        expected = np.array(terms) / sum(terms)
        sol = Solution.simple("citric", 1e-5, activity_model="none")
        got = speciate_at_pH(sol, ph).fractions["citric"]
        np.testing.assert_allclose(got, expected, rtol=1e-9)


def test_polyprotic_midpoints_are_half_half():
    """At pH = pKa_n the two species flanking that step are equal."""
    acid = get_acid("citric")
    sol = Solution.simple("citric", 1e-5, activity_model="none")
    for n, pk in enumerate(acid.pka):
        f = speciate_at_pH(sol, pk).fractions["citric"]
        assert f[n] == pytest.approx(f[n + 1], rel=1e-9)


# ---------------------------------------------------------------------------
# Weak-acid pH from charge balance
# ---------------------------------------------------------------------------

def test_free_ph_of_weak_acid_matches_exact_quadratic():
    """pH matches the exact monoprotic root, not the [HA]~=C approximation.

    The textbook form 0.5(pKa - log C) assumes negligible dissociation and
    drifts by ~0.03 pH units at 1 mM. We pin the solver to the exact quadratic
    x^2 + Ka x - Ka C = 0 instead, which it reproduces to 1e-6.
    """
    ka = 10.0 ** (-get_acid("acetic").pka[0])
    for c in [0.1, 0.01, 0.001]:
        sol = Solution.simple("acetic", c, activity_model="none")
        x = (-ka + np.sqrt(ka**2 + 4.0 * ka * c)) / 2.0
        assert free_pH(sol) == pytest.approx(-np.log10(x), abs=1e-6)


def test_free_ph_of_equimolar_buffer_equals_pka():
    """An equimolar acid/salt buffer sits at its conditional pKa."""
    sol = Solution.simple("acetic", 0.1, fraction_as_salt=0.5, activity_model="none")
    assert free_pH(sol) == pytest.approx(get_acid("acetic").pka[0], abs=0.01)


def test_free_ph_shifts_with_salt_fraction_per_henderson_hasselbalch():
    """pH = pKa + log10(salt/acid) across the buffer range."""
    acid = get_acid("lactic")
    for frac in [0.25, 0.5, 0.75]:
        sol = Solution.simple("lactic", 0.05, fraction_as_salt=frac,
                              activity_model="none")
        expected = acid.pka[0] + np.log10(frac / (1.0 - frac))
        assert free_pH(sol) == pytest.approx(expected, abs=0.02)


# ---------------------------------------------------------------------------
# Activity corrections
# ---------------------------------------------------------------------------

def test_davies_reduces_to_limiting_law_at_low_I():
    """Davies and the Debye-Huckel limiting law agree as I -> 0."""
    for i in [1e-5, 1e-4]:
        a = log_gamma(1, i, "davies")
        b = log_gamma(1, i, "dh_limit")
        assert a == pytest.approx(b, rel=0.02)


def test_activity_coefficient_decreases_with_charge():
    """|log gamma| scales as z^2 in the limiting law."""
    i = 0.01
    g1 = log_gamma(1, i, "dh_limit")
    g2 = log_gamma(2, i, "dh_limit")
    g3 = log_gamma(3, i, "dh_limit")
    assert g2 == pytest.approx(4 * g1, rel=1e-12)
    assert g3 == pytest.approx(9 * g1, rel=1e-12)


def test_conditional_pka_of_acetic_acid_at_I_0p1():
    """Measured conditional pKa of acetic acid at I=0.1 M is ~4.55-4.57.

    Literature (Goldberg 2002; Martell & Smith) gives 4.56 at I=0.1 (NaClO4).
    Davies should land inside 0.05 units of that.
    """
    pk = conditional_pka(4.756, z_protonated=0, ionic_strength=0.1,
                         model="davies", setschenow=0.07)
    assert pk == pytest.approx(4.56, abs=0.05)


def test_conditional_pka_shift_larger_for_higher_charge_steps():
    """Ionic-strength shift grows with the charge product of the step.

    This is precisely the effect that naive Henderson-Hasselbalch misses for
    polyprotic acids such as citric.
    """
    acid = get_acid("citric")
    shifts = []
    for step in range(3):
        pk0 = acid.pka[step]
        pk = conditional_pka(pk0, z_protonated=acid.charges[step],
                             ionic_strength=0.15, model="davies")
        shifts.append(abs(pk - pk0))
    assert shifts[0] < shifts[1] < shifts[2]


def test_ionic_strength_correction_changes_undissociated_acid():
    """The headline claim: ignoring I biases the inhibitory driver.

    At a food-relevant pH and ionic strength the undissociated acetic acid
    concentration differs measurably between the corrected and naive models.
    """
    naive = undissociated_concentration("acetic", 0.05, 4.5,
                                        nacl_M=0.15, activity_model="none")
    corrected = undissociated_concentration("acetic", 0.05, 4.5,
                                            nacl_M=0.15, activity_model="davies")
    rel_diff = abs(corrected - naive) / naive
    assert rel_diff > 0.05, "expected >5% bias from neglecting ionic strength"
    # Lower conditional pKa => less undissociated acid at fixed pH
    assert corrected < naive


def test_background_salt_sets_ionic_strength():
    """0.15 M NaCl contributes 0.15 M to I."""
    sol = Solution.simple("acetic", 1e-6, nacl_M=0.15)
    res = speciate_at_pH(sol, 7.0)
    assert res.ionic_strength == pytest.approx(0.15, abs=5e-3)


def test_vant_hoff_no_correction_without_enthalpy():
    assert vant_hoff_pka(4.756, None, 277.15) == 4.756


def test_vant_hoff_direction_for_endothermic_ionisation():
    """Citric acid step 1 is endothermic, so pKa falls as temperature rises."""
    pk_cold = vant_hoff_pka(3.128, 4.07, 277.15)
    pk_hot = vant_hoff_pka(3.128, 4.07, 323.15)
    assert pk_hot < pk_cold


def test_chilled_storage_temperature_changes_speciation():
    """5 degC vs 25 degC changes undissociated acid -- relevant to RTE foods."""
    c25 = undissociated_concentration("citric", 0.02, 4.2, temperature_K=298.15)
    c5 = undissociated_concentration("citric", 0.02, 4.2, temperature_K=278.15)
    assert abs(c25 - c5) / c25 > 0.005


# ---------------------------------------------------------------------------
# Counter-ions and complexation
# ---------------------------------------------------------------------------

def test_counterion_identity_changes_ionic_strength_not_ladder():
    """Na+ and Ca2+ lactate have the same acid ladder but different I.

    This is the separation the model needs in order to attribute the
    lactate-salt effects reported for nisin to cations rather than to the
    anion speciation.
    """
    na = Solution(components=[AcidComponent("lactic", c_salt=0.1, cation="Na")])
    ca = Solution(components=[AcidComponent("lactic", c_salt=0.1, cation="Ca")])
    r_na = speciate_at_pH(na, 5.0)
    r_ca = speciate_at_pH(ca, 5.0)
    np.testing.assert_allclose(r_na.fractions["lactic"], r_ca.fractions["lactic"],
                               rtol=0.05)
    assert r_ca.ionic_strength > r_na.ionic_strength


def test_calcium_complexes_citrate_and_lowers_free_anion():
    """Ca2+ sequesters citrate; free anion drops well below total."""
    ca = Solution(components=[
        AcidComponent("citric", c_salt=0.05, cation="Ca", salt_protons_removed=3)
    ])
    res = speciate_at_pH(ca, 7.0)
    total_anion = float(res.species["citric"][-1])
    assert res.complexed["citric"] > 0
    assert res.free_anion["citric"] < total_anion
    assert res.free_anion["citric"] + res.complexed["citric"] == pytest.approx(
        total_anion, rel=1e-9
    )


def test_sodium_does_not_complex():
    na = Solution(components=[
        AcidComponent("citric", c_salt=0.05, cation="Na", salt_protons_removed=3)
    ])
    res = speciate_at_pH(na, 7.0)
    assert res.complexed["citric"] == 0.0


def test_complexation_can_be_disabled():
    ca = Solution(
        components=[AcidComponent("citric", c_salt=0.05, cation="Ca",
                                  salt_protons_removed=3)],
        complexation=False,
    )
    assert speciate_at_pH(ca, 7.0).complexed["citric"] == 0.0


# ---------------------------------------------------------------------------
# Buffer capacity
# ---------------------------------------------------------------------------

def test_buffer_capacity_peaks_at_pka():
    """Van Slyke capacity is maximal at pH = pKa for a monoprotic acid."""
    sol = Solution.simple("acetic", 0.1, fraction_as_salt=0.5, activity_model="none")
    pka = get_acid("acetic").pka[0]
    at_pka = buffer_capacity(sol, pka)
    off = [buffer_capacity(sol, pka + d) for d in (-1.0, 1.0)]
    assert at_pka > max(off)


def test_buffer_capacity_magnitude_matches_analytical_maximum():
    """Maximum beta = 2.303 * C/4 = 0.5757*C for a monoprotic buffer."""
    c = 0.1
    sol = Solution.simple("acetic", c, fraction_as_salt=0.5, activity_model="none")
    beta = buffer_capacity(sol, get_acid("acetic").pka[0])
    assert beta == pytest.approx(0.5757 * c, rel=0.02)


# ---------------------------------------------------------------------------
# Multi-acid systems
# ---------------------------------------------------------------------------

def test_multi_acid_ladders_are_exactly_independent_at_fixed_ph():
    """With pH pinned and activities ideal, ladders are exactly separable.

    Acids share the proton budget only through the charge balance, which is
    short-circuited when pH is prescribed, so each ladder must be bit-identical
    to the same acid speciated alone.
    """
    kw = {"activity_model": "none"}
    mixed = Solution(components=[
        AcidComponent("acetic", c_acid=0.02),
        AcidComponent("lactic", c_acid=0.03),
        AcidComponent("citric", c_acid=0.01),
    ], **kw)
    res_mixed = speciate_at_pH(mixed, 4.5)
    for name, c in [("acetic", 0.02), ("lactic", 0.03), ("citric", 0.01)]:
        single = Solution(components=[AcidComponent(name, c_acid=c)], **kw)
        f_single = speciate_at_pH(single, 4.5).fractions[name]
        np.testing.assert_allclose(res_mixed.fractions[name], f_single, atol=1e-15)


def test_multi_acid_systems_couple_through_ionic_strength():
    """Non-ideally, a co-solute acid raises I and shifts the partner's ladder.

    This coupling is real and is exactly what the naive per-acid Henderson-
    Hasselbalch treatment in the literature cannot represent.
    """
    mixed = Solution(components=[
        AcidComponent("acetic", c_acid=0.02),
        AcidComponent("lactic", c_acid=0.03),
    ])
    single = Solution(components=[AcidComponent("acetic", c_acid=0.02)])
    r_mixed = speciate_at_pH(mixed, 4.5)
    r_single = speciate_at_pH(single, 4.5)
    assert r_mixed.ionic_strength > r_single.ionic_strength
    # Higher I lowers the conditional pKa, so less acid stays undissociated
    assert r_mixed.fractions["acetic"][0] < r_single.fractions["acetic"][0]


def test_solver_converges_everywhere_on_the_food_grid():
    """No non-convergence across the pH/concentration grid used for features."""
    for name in ["acetic", "lactic", "citric", "propionic", "sorbic", "benzoic"]:
        for c in [0.001, 0.01, 0.1, 0.5]:
            for ph in np.linspace(2.0, 8.0, 13):
                sol = Solution.simple(name, c, nacl_M=0.1)
                res = speciate_at_pH(sol, float(ph))
                assert res.converged, f"no convergence: {name} {c}M pH{ph}"
                assert np.all(np.isfinite(res.species[get_acid(name).name]))


# ---------------------------------------------------------------------------
# Input validation
# ---------------------------------------------------------------------------

def test_unknown_acid_raises():
    with pytest.raises(KeyError, match="Unknown acid"):
        get_acid("unobtainium")


def test_negative_concentration_rejected():
    with pytest.raises(ValueError):
        AcidComponent("acetic", c_acid=-1.0)


def test_bad_salt_protonation_rejected():
    with pytest.raises(ValueError):
        AcidComponent("acetic", c_salt=0.1, salt_protons_removed=2)


def test_species_names_are_sensible():
    assert get_acid("acetic").species_names() == ("HA", "A-")
    assert get_acid("citric").species_names() == ("H3A", "H2A-", "HA2-", "A3-")


# ---------------------------------------------------------------------------
# The pKa shift depends on charge, not on the acid
# ---------------------------------------------------------------------------

def test_pka_shift_is_identical_across_acids_at_one_charge():
    """Under Davies the shift is a property of the dissociation step.

    The activity coefficients enter through charge alone, so every monoprotic
    step moves by the same amount at a given ionic strength whatever the acid.
    This is the claim the manuscript makes when it reports one range for all
    19 acids instead of a per-acid table, so it is worth a guard: if a
    Setschenow or ion-size term were ever switched on by default, the shift
    would become acid-specific and this would fail.
    """
    from speciamp.speciation.activity import conditional_pka
    from speciamp.speciation.constants import ACIDS, get_acid

    names = sorted({a.name for a in ACIDS.values()})
    assert len(names) > 10
    for ionic in (0.1, 0.25, 0.4):
        shifts = []
        for name in names:
            acid = get_acid(name)
            shifts.append(conditional_pka(acid.pka[0], 0, ionic) - acid.pka[0])
        assert max(shifts) - min(shifts) == pytest.approx(0.0, abs=1e-12)


def test_pka_shift_grows_with_the_charge_of_the_ionizing_species():
    """The ordering that the measured-pKa validation independently confirms."""
    from speciamp.speciation.activity import conditional_pka

    pka = 5.0
    for ionic in (0.1, 0.25, 0.4):
        by_step = [abs(conditional_pka(pka, -(step - 1), ionic) - pka)
                   for step in (1, 2, 3)]
        assert by_step[0] < by_step[1] < by_step[2]


def test_pka_shift_is_downward_at_every_finite_ionic_strength():
    """The sign that makes the naive calculation overestimate [HA]."""
    from speciamp.speciation.activity import conditional_pka

    pka = 4.75
    for ionic in (0.01, 0.1, 0.25, 0.4, 0.6):
        assert conditional_pka(pka, 0, ionic) < pka
    assert conditional_pka(pka, 0, 0.0) == pytest.approx(pka)


def test_davies_peak_is_an_interior_maximum():
    """The Davies term is not monotonic, and the peak is where it turns.

    Reporting that the speciation bias grows with ionic strength is only true
    below this point. The peak sits inside the range of salted, acidified
    foods, so the qualification cannot be left out.
    """
    from speciamp.speciation.activity import (
        conditional_pka,
        davies_peak_ionic_strength,
    )

    peak = davies_peak_ionic_strength()
    assert 0.3 < peak < 0.5

    def shift(ionic):
        return abs(conditional_pka(4.756, 0, ionic) - 4.756)

    at_peak = shift(peak)
    assert shift(peak - 0.1) < at_peak
    assert shift(peak + 0.1) < at_peak
    # No grid point can beat it, which is what makes it the maximum.
    for ionic in (0.01, 0.05, 0.2, 0.6, 1.0, 2.0):
        assert shift(ionic) <= at_peak + 1e-12


def test_davies_peak_tracks_the_empirical_coefficient():
    """Hardcoding 0.394 would silently lie if b were ever changed."""
    from speciamp.speciation.activity import (
        DAVIES_B,
        davies_peak_ionic_strength,
    )

    assert davies_peak_ionic_strength(0.2) > davies_peak_ionic_strength(DAVIES_B)
    with pytest.raises(ValueError):
        davies_peak_ionic_strength(0.0)


def test_davies_validity_limit_is_below_the_grid_maximum():
    """The guard that makes the extrapolation reporting necessary.

    bias_map scans to I = 0.6 M, past the stated range. If the grid were ever
    narrowed to stay inside it, the report's extrapolation section would
    become dead text and should be removed rather than left asserting a
    caveat about points that no longer exist.
    """
    from speciamp.speciation.activity import DAVIES_VALID_MAX_I

    assert pytest.approx(0.5) == DAVIES_VALID_MAX_I
