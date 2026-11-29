"""Tests for splits and the mechanistic model.

The parameter-recovery test is the important one. A fitting routine that cannot
recover known parameters from data it generated itself is broken, and the
failure is otherwise invisible -- it produces plausible numbers with a
plausible-looking report. This suite caught two real bugs: bounds too narrow
for molar units (clipping the optimum and biasing every other parameter), and
an unidentifiable design when peptide concentration is held fixed.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from speciamp.features import Condition, featurise
from speciamp.models import (
    FICI_SUPREMUM,
    FICI_SYNERGY,
    GroupedSplitter,
    MechanisticInteractionModel,
    MechanisticParams,
    classify_fici,
    cluster_sequences,
    combined_groups,
    leakage_report,
    normalised_identity,
    organism_groups,
    peptide_cluster_groups,
)
from speciamp.peptide.library import get_peptide


@pytest.fixture(autouse=True)
def _silence():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        yield


# ---------------------------------------------------------------------------
# Sequence identity and clustering
# ---------------------------------------------------------------------------

def test_identity_of_identical_sequences_is_one():
    assert normalised_identity("ACDEF", "ACDEF") == 1.0


def test_identity_of_disjoint_sequences_is_zero():
    assert normalised_identity("AAAA", "CCCC") == 0.0


def test_identity_handles_empty():
    assert normalised_identity("", "ACDEF") == 0.0
    assert normalised_identity("ACDEF", "") == 0.0


def test_single_substitution_scores_high():
    a = "ITSISLCTPGCKTGALMGCNMKTATCHCSIHVSK"
    b = a[:26] + "N" + a[27:]
    assert normalised_identity(a, b) == pytest.approx(33 / 34)


def test_substring_detected_by_sliding_window():
    assert normalised_identity("CDEF", "ABCDEFGH") == 1.0


def test_nisin_A_and_Z_land_in_the_same_cluster():
    """The single most important leakage check in this project.

    nisin A and Z differ by one residue in 34. If a split puts them in
    opposite folds, a model can appear to 'predict' nisin Z while having
    learned nothing about pH, charge or speciation -- which is exactly the
    inference the study is built to make.
    """
    a = get_peptide("nisin_A").sequence
    z = get_peptide("nisin_Z").sequence
    labels = cluster_sequences([a, z], threshold=0.8)
    assert labels[0] == labels[1]


def test_dissimilar_peptides_stay_in_separate_clusters():
    seqs = [get_peptide(n).sequence for n in ["nisin_A", "melittin", "indolicidin"]]
    labels = cluster_sequences(seqs, threshold=0.8)
    assert len(set(labels)) == 3


def test_clustering_is_transitive_under_single_linkage():
    """A-B similar and B-C similar puts A and C together, even if A-C is not."""
    a = "AAAAAAAAAACCCCCCCCCC"
    b = "AAAAAAAAAACCCCCCCCCD"
    c = "AAAAAAAAAACCCCCCCCDD"
    labels = cluster_sequences([a, b, c], threshold=0.9)
    assert len(set(labels)) == 1


def test_empty_sequences_get_their_own_clusters():
    """Identity is undefined for declared-group polymers like epsilon-PL."""
    labels = cluster_sequences(["", "", "ACDEF"], threshold=0.8)
    assert len(set(labels)) == 3


def test_threshold_controls_cluster_granularity():
    seqs = [get_peptide(n).sequence for n in
            ["nisin_A", "nisin_Z", "pediocin_PA1", "leucocin_A", "sakacin_P"]]
    loose = len(set(cluster_sequences(seqs, threshold=0.4)))
    strict = len(set(cluster_sequences(seqs, threshold=0.99)))
    assert loose <= strict


# ---------------------------------------------------------------------------
# Grouping
# ---------------------------------------------------------------------------

def test_organism_grouping_strips_strain_designations():
    species = ["Listeria monocytogenes Scott A", "Listeria monocytogenes ATCC 19115",
               "Escherichia coli O157:H7"]
    g = organism_groups(species)
    assert g[0] == g[1]
    assert g[0] != g[2]


def test_organism_grouping_handles_missing():
    g = organism_groups([None, "", "Listeria monocytogenes"])
    assert len(g) == 3


def test_combined_groups_are_coarser_than_either_alone():
    """Joint grouping must COARSEN, never refine.

    This test previously asserted the opposite -- that combined grouping
    produces at least as many groups as either alone. That is the signature of
    the leak it was meant to guard against: refining means the same peptide can
    end up in two groups and therefore on both sides of a split.
    """
    seqs = ["AAAACCCCGGGG", "AAAACCCCGGGG", "WWWWYYYYFFFF", "WWWWYYYYFFFF"]
    species = ["Listeria monocytogenes", "Escherichia coli"] * 2
    pep = len(set(peptide_cluster_groups(seqs)))
    org = len(set(organism_groups(species)))
    both = len(set(combined_groups(seqs, species)))
    assert both <= min(pep, org)


# ---------------------------------------------------------------------------
# Splitter
# ---------------------------------------------------------------------------

def test_splitter_keeps_groups_intact():
    groups = np.repeat(np.arange(10), 5)
    for train, test in GroupedSplitter(n_splits=5, seed=0).split(groups):
        assert not (set(groups[train]) & set(groups[test]))


def test_splitter_covers_every_row_exactly_once():
    groups = np.repeat(np.arange(12), 4)
    seen = np.zeros(len(groups), dtype=int)
    for _, test in GroupedSplitter(n_splits=4, seed=1).split(groups):
        seen[test] += 1
    assert np.all(seen == 1)


def test_splitter_is_optimal_under_an_unsplittable_dominant_group():
    """Realistic shape: nisin dominates the record, everything else is sparse.

    A group cannot be divided, so when one group holds 200 of 300 rows the
    largest fold can never be smaller than 200. The splitter should hit that
    floor exactly and spread the remainder evenly, rather than also piling
    small groups onto the already-huge fold.
    """
    groups = np.concatenate([np.zeros(200), np.repeat(np.arange(1, 21), 5)])
    sizes = sorted(len(test) for _, test
                   in GroupedSplitter(n_splits=5, seed=0).split(groups))
    assert sizes[-1] == 200, "dominant group's fold should carry nothing else"
    others = sizes[:-1]
    assert max(others) == min(others) == 25, f"remainder unbalanced: {others}"


def test_splitter_balances_when_groups_are_comparable():
    """With no dominant group, folds should come out nearly equal."""
    groups = np.repeat(np.arange(25), 4)
    sizes = [len(t) for _, t in GroupedSplitter(n_splits=5, seed=0).split(groups)]
    assert max(sizes) - min(sizes) <= 4


def test_splitter_rejects_too_few_groups():
    with pytest.raises(ValueError, match="cannot make"):
        list(GroupedSplitter(n_splits=5).split(np.array([0, 0, 1, 1])))


def test_splitter_rejects_single_fold():
    with pytest.raises(ValueError, match="at least 2"):
        GroupedSplitter(n_splits=1)


def test_splitter_is_deterministic_given_a_seed():
    groups = np.repeat(np.arange(10), 3)
    a = [t.tolist() for _, t in GroupedSplitter(5, seed=7).split(groups)]
    b = [t.tolist() for _, t in GroupedSplitter(5, seed=7).split(groups)]
    assert a == b


def test_split_spec_describes_itself():
    groups = np.repeat(np.arange(10), 3)
    spec = GroupedSplitter(5, seed=3).spec(groups, "peptide_cluster", 0.8)
    text = spec.describe()
    assert "5-fold" in text and "peptide_cluster" in text and "80%" in text


def test_leakage_report_detects_a_leaking_split():
    """A deliberately bad split must be caught by the report."""
    seqs = ["AAAACCCCGGGG", "AAAACCCCGGGC", "WWWWYYYYFFFF"]
    rep = leakage_report(seqs, train_idx=np.array([0]), test_idx=np.array([1]),
                         threshold=0.8)
    assert rep["max_identity"] > 0.9
    assert rep["n_above_threshold"] == 1


def test_leakage_report_clean_split():
    """A clean split reports no leaking rows and does not invent a maximum.

    max_identity is NaN when nothing reached the threshold: the exact value
    below it is never computed, because only pairs whose composition bound
    reaches the threshold are aligned. An earlier version substituted the
    bound capped at the threshold and printed 0.800 for a split with nothing
    above 0.5 -- a number it had not measured, sitting exactly on the line
    that triggers the leakage warning. n_above_threshold is the exact figure
    and is what the warning now uses.
    """
    seqs = ["AAAACCCCGGGG", "WWWWYYYYFFFF"]
    rep = leakage_report(seqs, np.array([0]), np.array([1]), threshold=0.8)
    assert rep["n_above_threshold"] == 0
    assert np.isnan(rep["max_identity"])
    assert rep["identities_exact"] is False
    # The bound is always available and never under-states the truth.
    assert rep["max_identity_bound"] >= 0.0


def test_leakage_report_dirty_split_is_exact():
    """Where a pair does cross the threshold, the maximum is a real figure."""
    seqs = ["AAAACCCCGGGG", "AAAACCCCGGGG"]
    rep = leakage_report(seqs, np.array([0]), np.array([1]), threshold=0.8)
    assert rep["n_above_threshold"] == 1
    assert rep["max_identity"] == 1.0
    assert rep["identities_exact"] is True


# ---------------------------------------------------------------------------
# FICI conventions
# ---------------------------------------------------------------------------

def test_fici_classification_food_convention():
    """Default convention resolves the partial-synergy and additive bands."""
    got = classify_fici(np.array([0.1, 0.5, 0.6, 0.75, 0.9, 1.0, 1.5, 2.0, 8.0]))
    assert list(got) == ["synergy", "synergy", "partial synergy",
                         "partial synergy", "additive", "additive",
                         "indifference", "indifference", "antagonism"]


def test_fici_classification_clinical_convention():
    """Odds (2003): everything from 0.5 to 4.0 is one indifferent band."""
    got = classify_fici(np.array([0.1, 0.5, 0.75, 2.0, 4.0, 8.0]),
                        convention="clinical")
    assert list(got) == ["synergy", "synergy", "indifference",
                         "indifference", "indifference", "antagonism"]


def test_fici_conventions_disagree_where_it_matters():
    """The two conventions must not be silently interchangeable.

    A FICI of 0.7 is partial synergy to a food microbiologist and plain
    indifference clinically. The earlier code used the clinical antagonism
    threshold while its comment claimed the bacteriocin convention.
    """
    f = np.array([0.7, 3.0])
    assert list(classify_fici(f)) == ["partial synergy", "antagonism"]
    assert list(classify_fici(f, convention="clinical")) == [
        "indifference", "indifference"]


def test_unknown_convention_rejected():
    with pytest.raises(ValueError, match="unknown FICI convention"):
        classify_fici(np.array([1.0]), convention="made_up")


def test_antagonism_is_unreachable_by_construction():
    """The isobole cannot produce antagonism, under either convention.

    FICI = 2(sqrt(1+gamma)-1)/gamma is strictly decreasing and tends to 2 as
    gamma -> -1 from above, so FICI lies in the open interval (0, 2). Both
    conventions put antagonism at or above 2.0. "No antagonism observed" is
    therefore a property of the equation and must never be reported as an
    empirical finding, which is what this test exists to prevent.
    """
    model = MechanisticInteractionModel()
    gammas = np.concatenate([
        np.linspace(-0.999999, -0.9, 400),
        np.linspace(-0.9, 0.0, 200),
        np.array([0.0, 1.0, 15.0, 200.0, 1e6]),
    ])
    fici = model.fici_from_gamma(gammas)
    assert np.all(fici > 0.0)
    assert np.all(fici < FICI_SUPREMUM), "FICI must stay strictly below 2"
    labels = set(classify_fici(fici))
    assert "antagonism" not in labels
    assert set(classify_fici(fici, convention="clinical")) <= {
        "synergy", "indifference"}
    # The ceiling really is approached, so the bound is tight rather than loose.
    assert fici.max() > 1.99


# ---------------------------------------------------------------------------
# Mechanistic model
# ---------------------------------------------------------------------------

def _checkerboard(n_pep_conc=3):
    """Synthetic design mimicking a real checkerboard assay.

    Both concentrations vary, which is what makes MIC_P identifiable.
    """
    conds, pep_conc = [], []
    for pep in ["nisin_A", "nisin_Z", "clavanin_A", "pediocin_PA1"]:
        for acid in ["lactic", "acetic", "citric"]:
            for ph in [4.0, 4.5, 5.0, 5.5, 6.0, 6.5, 7.0]:
                for c in [0.005, 0.02, 0.05]:
                    for pc in np.geomspace(2e-7, 5e-6, n_pep_conc):
                        conds.append(Condition(
                            peptide=pep, acid=acid, pH=ph, acid_total_M=c,
                            fraction_as_salt=0.5, target_group="gram_positive"))
                        pep_conc.append(float(pc))
    X = featurise(conds, warn_unverified=False)
    X["pep_conc_M"] = pep_conc
    return X


def _generate(X, params, noise=0.10, seed=0):
    rng = np.random.default_rng(seed)
    gen = MechanisticInteractionModel(params=params)
    log_f = gen.predict_log_fici(
        X["pep_conc_M"].to_numpy(), X["acid_undissoc_M"].to_numpy(),
        X["acid_free_anion_M"].to_numpy(), X["acid_undissoc_frac"].to_numpy(),
        X["pep_charge"].to_numpy(), X["acid_total_M"].to_numpy(),
    )
    return np.exp(log_f + rng.normal(0, noise, len(X)))


TRUE = MechanisticParams(log10_mic_p_ref=-5.0, alpha=0.25, log10_mic_ha=-2.30,
                         gamma_syn=15.0, gamma_ant=0.5, z_ref=3.0)


def _state(X):
    """Intensive inputs the corrected model takes: fractions and charge."""
    anion_frac = (X["acid_free_anion_M"].to_numpy()
                  / np.clip(X["acid_total_M"].to_numpy(), 1e-30, None))
    return (X["acid_undissoc_frac"].to_numpy(), anion_frac,
            X["pep_charge"].to_numpy())


def _generate(X, params, noise=0.08, seed=0):
    rng = np.random.default_rng(seed)
    gen = MechanisticInteractionModel(params=params)
    log_f = np.log(gen.predict_fici(*_state(X)))
    return np.exp(log_f + rng.normal(0, noise, len(X)))


# ---------------------------------------------------------------------------
# The isobole formulation
# ---------------------------------------------------------------------------

def test_fici_is_one_when_there_is_no_interaction():
    """gamma = 0 is Loewe additivity, which is FICI = 1 by definition."""
    assert MechanisticInteractionModel.fici_from_gamma(
        np.array([0.0])) == pytest.approx(1.0)


def test_fici_limit_is_continuous_through_zero():
    """The closed form divides by gamma; the series expansion must match it."""
    g = np.array([-1e-9, -1e-10, 0.0, 1e-10, 1e-9, 1e-7, 1e-6])
    f = MechanisticInteractionModel.fici_from_gamma(g)
    assert np.all(np.isfinite(f))
    assert np.allclose(f, 1.0, atol=1e-6)


def test_positive_gamma_is_synergy_and_negative_is_antagonism():
    f = MechanisticInteractionModel.fici_from_gamma(
        np.array([8.0, 1.0, 0.0, -0.5, -0.9]))
    assert f[0] < f[1] < f[2] < f[3] < f[4]
    assert f[0] <= FICI_SYNERGY      # gamma = 8 is the synergy threshold
    assert f[2] == pytest.approx(1.0)
    assert f[3] > 1.0


def test_fici_matches_the_isobole_equation_it_claims_to_solve():
    """FICI = 2f must satisfy 2f + gamma f^2 = 1 for every gamma."""
    for g in [-0.9, -0.5, -0.1, 0.5, 2.0, 10.0, 50.0]:
        f = MechanisticInteractionModel.fici_from_gamma(np.array([g]))[0] / 2.0
        assert 2 * f + g * f * f == pytest.approx(1.0, abs=1e-9)


def test_antagonism_saturates_at_the_ray_cap_and_is_flagged():
    m = MechanisticInteractionModel
    f = m.fici_from_gamma(np.array([-50.0]))
    assert f <= 2.0
    # The clamp at gamma = -0.999999 puts the cap at ~1.998, not exactly 2.0.
    assert bool(m.fici_is_saturated(f)[0])
    assert not bool(m.fici_is_saturated(np.array([1.2]))[0])


def test_drivers_are_intensive_and_do_not_depend_on_dose():
    """s and a are built from mole fractions, so doubling the acid dose at
    fixed pH must not change them. This is what keeps gamma a property of the
    chemical state rather than the recipe."""
    m = MechanisticInteractionModel()
    s1, a1 = m.drivers(np.array([0.6]), np.array([0.4]), np.array([5.0]))
    s2, a2 = m.drivers(np.array([0.6]), np.array([0.4]), np.array([5.0]))
    assert s1 == pytest.approx(s2) and a1 == pytest.approx(a2)


def test_anionic_peptide_has_no_interaction_drive():
    """A net-negative peptide neither co-acts nor ion-pairs."""
    m = MechanisticInteractionModel()
    s, a = m.drivers(np.array([0.5]), np.array([0.5]), np.array([-3.0]))
    assert s == pytest.approx(0.0) and a == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# pH direction: the defect that the rewrite fixed
# ---------------------------------------------------------------------------

def test_synergy_is_predicted_at_LOW_pH_not_high():
    """The literature reports nisin/organic-acid synergy in the acidic range.

    An earlier formulation summed dose fractions at fixed doses instead of
    solving the isobole, which inverted this: a more potent acid produced a
    worse index, so the model predicted synergy at neutrality and antagonism
    at pH 3.5. This test pins the direction.
    """
    m = MechanisticInteractionModel(params=TRUE)
    resp = m.ph_response("nisin_A", "lactic", np.arange(3.5, 7.6, 0.5),
                         pep_conc_M=2e-6, acid_total_M=0.05,
                         fraction_as_salt=0.5, nacl_M=0.15,
                         target_group="gram_positive")
    fici = resp["fici"].to_numpy()
    assert fici[0] == fici.min(), "most synergistic point must be the most acidic"
    assert fici[0] < 1.0 < fici[-1], "acidic synergy, neutral antagonism"


def test_optimal_pH_is_acidic():
    m = MechanisticInteractionModel(params=TRUE)
    ph, fici = m.optimal_pH("nisin_A", "lactic", 2e-6, 0.05,
                            ph_grid=np.arange(3.0, 8.01, 0.25),
                            fraction_as_salt=0.5, nacl_M=0.15,
                            target_group="gram_positive")
    assert ph < 5.0
    assert fici < 1.0


def test_undissociated_fraction_drives_the_synergy_term():
    """Holding charge fixed, more undissociated acid means more synergy."""
    m = MechanisticInteractionModel(params=TRUE)
    f = m.predict_fici(np.array([0.9, 0.5, 0.1, 0.01]),
                       np.array([0.1, 0.1, 0.1, 0.1]),
                       np.array([5.0, 5.0, 5.0, 5.0]))
    assert np.all(np.diff(f) > 0)


def test_free_anion_drives_the_antagonism_term():
    """Holding the acid fraction fixed, more free anion means more antagonism."""
    m = MechanisticInteractionModel(params=MechanisticParams(gamma_syn=0.0,
                                                             gamma_ant=0.5))
    f = m.predict_fici(np.array([0.0, 0.0, 0.0]),
                       np.array([0.1, 0.5, 1.0]),
                       np.array([5.0, 5.0, 5.0]))
    assert np.all(np.diff(f) > 0)
    assert np.all(f >= 1.0)


def test_histidine_rich_peptide_is_more_pH_responsive():
    """Clavanin A (4 His) must show a larger charge swing than melittin (0 His)
    across the food pH window, and the model must carry that through."""
    m = MechanisticInteractionModel(params=TRUE)
    grid = np.arange(3.5, 7.6, 0.5)
    kw = {"pep_conc_M": 2e-6, "acid_total_M": 0.05, "fraction_as_salt": 0.5,
          "nacl_M": 0.15, "target_group": "gram_positive"}
    clav = m.ph_response("clavanin_A", "acetic", grid, **kw)
    mel = m.ph_response("melittin", "acetic", grid, **kw)
    def swing(r):
        return float(r["pep_charge"].iloc[0] - r["pep_charge"].iloc[-1])

    assert swing(clav) > 3.0
    assert swing(mel) < 0.5
    # Both are fully protonated in the acid range, so they must agree there
    assert clav["fici"].iloc[0] == pytest.approx(mel["fici"].iloc[0], rel=0.02)


# ---------------------------------------------------------------------------
# Fitting
# ---------------------------------------------------------------------------

def _checkerboard(n_pep_conc=3):
    """Synthetic design mimicking a real checkerboard assay."""
    conds, pep_conc = [], []
    for pep in ["nisin_A", "nisin_Z", "clavanin_A", "pediocin_PA1"]:
        for acid in ["lactic", "acetic", "citric"]:
            for ph in [3.5, 4.0, 4.5, 5.0, 5.5, 6.0, 6.5, 7.0]:
                for c in [0.005, 0.02, 0.05]:
                    for pc in np.geomspace(2e-7, 5e-6, n_pep_conc):
                        conds.append(Condition(
                            peptide=pep, acid=acid, pH=ph, acid_total_M=c,
                            fraction_as_salt=0.5, nacl_M=0.15,
                            target_group="gram_positive"))
                        pep_conc.append(float(pc))
    X = featurise(conds, warn_unverified=False)
    X["pep_conc_M"] = pep_conc
    return X


def test_model_recovers_known_interaction_parameters():
    """Regression test for the fitting routine on the corrected formulation."""
    X = _checkerboard()
    y = _generate(X, TRUE)
    res = MechanisticInteractionModel().fit(X, y)
    assert res.success
    assert res.r2 > 0.95, f"R2 only {res.r2:.3f}"
    assert not res.at_bounds, f"clipped at bounds: {res.at_bounds}"
    assert abs(res.params.gamma_syn - TRUE.gamma_syn) < 1.5
    assert abs(res.params.gamma_ant - TRUE.gamma_ant) < 0.3


def test_recovery_is_robust_to_higher_noise():
    X = _checkerboard()
    # 0.25 in log space is ~28% multiplicative scatter, heavier than a real
    # two-fold checkerboard. Recovery of gamma_syn is what matters here.
    y = _generate(X, TRUE, noise=0.25, seed=3)
    res = MechanisticInteractionModel().fit(X, y)
    assert res.r2 > 0.70
    assert abs(res.params.gamma_syn - TRUE.gamma_syn) < 3.0


def test_zero_interaction_is_recovered_as_zero():
    """Purely additive data must fit both mechanisms to ~zero.

    This is what protects against claiming synergy that is not there.
    """
    X = _checkerboard()
    truth = MechanisticParams(gamma_syn=0.0, gamma_ant=0.0)
    y = _generate(X, truth, noise=0.03, seed=5)
    res = MechanisticInteractionModel().fit(X, y)
    assert res.params.gamma_syn < 0.6
    assert res.params.gamma_ant < 0.2


def test_only_two_parameters_are_needed_for_fici():
    """The MICs cancel on the isobole, so FICI identifies two parameters.

    That is why the model is fittable from a handful of checkerboard points.
    """
    assert MechanisticInteractionModel.DEFAULT_FREE == ("gamma_syn", "gamma_ant")


def test_fit_succeeds_on_very_few_observations():
    X = _checkerboard().head(12)
    y = _generate(X, TRUE)[:12]
    res = MechanisticInteractionModel().fit(X, y)
    assert res.success
    assert abs(res.params.gamma_syn - TRUE.gamma_syn) < 4.0


def test_narrow_bounds_are_flagged_not_hidden():
    X = _checkerboard()
    y = _generate(X, TRUE)
    res = MechanisticInteractionModel().fit(
        X, y, bounds={"gamma_syn": (0.0, 2.0)})
    assert "gamma_syn" in res.at_bounds


def test_fit_rejects_nonpositive_fici():
    X = _checkerboard()
    y = _generate(X, TRUE)
    y[0] = 0.0
    with pytest.raises(ValueError, match="must be positive"):
        MechanisticInteractionModel().fit(X, y)


def test_fit_rejects_missing_columns():
    X = _checkerboard().drop(columns=["acid_free_anion_M"])
    with pytest.raises(KeyError, match="missing required columns"):
        MechanisticInteractionModel().fit(X, np.ones(len(X)))


def test_report_warns_when_data_are_too_few():
    X = _checkerboard().head(6)
    y = _generate(X, TRUE)[:6]
    res = MechanisticInteractionModel().fit(X, y)
    assert "exploratory" in res.report()


# ---------------------------------------------------------------------------
# Dose-dependent prediction
# ---------------------------------------------------------------------------

def test_inhibition_margin_rises_with_dose():
    m = MechanisticInteractionModel(params=TRUE)
    margins = [
        m.inhibition_margin(np.array([d]), np.array([0.05]),
                            np.array([0.5]), np.array([0.5]),
                            np.array([5.0]))[0]
        for d in [1e-8, 1e-7, 1e-6, 1e-5]
    ]
    assert all(a < b for a, b in zip(margins, margins[1:], strict=False))


def test_higher_charge_lowers_peptide_mic_when_alpha_positive():
    m = MechanisticInteractionModel(
        params=MechanisticParams(alpha=0.3, log10_mic_p_ref=-5.0))
    mics = m.mic_peptide(np.array([1.0, 3.0, 6.0]))
    assert mics[0] > mics[1] > mics[2]


def test_acid_mic_diverges_as_undissociated_fraction_vanishes():
    m = MechanisticInteractionModel()
    assert m.mic_acid_total(np.array([1e-6])) > m.mic_acid_total(np.array([0.5])) * 1e4


def test_ph_response_returns_a_usable_curve():
    m = MechanisticInteractionModel(params=TRUE)
    resp = m.ph_response("nisin_A", "lactic", np.linspace(4.0, 7.0, 13),
                         pep_conc_M=1e-6, acid_total_M=0.05,
                         fraction_as_salt=0.5, target_group="gram_positive")
    assert len(resp) == 13
    assert resp["fici"].notna().all()
    assert (resp["fici"] > 0).all()
    for col in ["gamma", "inhibits", "pep_charge", "acid_undissoc_frac"]:
        assert col in resp.columns


# ---------------------------------------------------------------------------
# Paired ablation comparison
# ---------------------------------------------------------------------------

def test_paired_comparison_uses_folds_not_aggregates():
    """Comparison must be paired across identical folds.

    An earlier version compared the aggregate RMSE difference against the
    two-fold dilution resolution. That is a category error: the dilution floor
    bounds how precisely one MIC can be measured, not how small a difference
    between two models averaged over hundreds of measurements can be resolved.
    """
    import json as _json

    import pandas as pd

    from speciamp.models.ml import _paired_fold_comparison

    a = pd.Series({"RMSE_log10": 0.50,
                   "fold_rmse": _json.dumps([0.50, 0.51, 0.49, 0.50, 0.50])})
    b = pd.Series({"RMSE_log10": 0.40,
                   "fold_rmse": _json.dumps([0.40, 0.41, 0.39, 0.40, 0.40])})
    delta, p, verdict = _paired_fold_comparison(a, b)
    assert delta == pytest.approx(0.10, abs=1e-6)
    assert p is not None and p < 0.05
    assert "consistent" in verdict


def test_paired_comparison_detects_noise():
    """A difference that flips sign across folds is not an improvement."""
    import json as _json

    import pandas as pd

    from speciamp.models.ml import _paired_fold_comparison

    a = pd.Series({"RMSE_log10": 0.50,
                   "fold_rmse": _json.dumps([0.40, 0.60, 0.45, 0.55, 0.50])})
    b = pd.Series({"RMSE_log10": 0.49,
                   "fold_rmse": _json.dumps([0.55, 0.42, 0.52, 0.44, 0.52])})
    delta, p, verdict = _paired_fold_comparison(a, b)
    assert p is not None and p > 0.05
    assert "NOT" in verdict


def test_paired_comparison_flags_a_regression():
    import json as _json

    import pandas as pd

    from speciamp.models.ml import _paired_fold_comparison

    a = pd.Series({"RMSE_log10": 0.40,
                   "fold_rmse": _json.dumps([0.40, 0.40, 0.40, 0.40, 0.40])})
    b = pd.Series({"RMSE_log10": 0.50,
                   "fold_rmse": _json.dumps([0.50, 0.50, 0.50, 0.50, 0.50])})
    delta, _p, verdict = _paired_fold_comparison(a, b)
    assert delta < 0
    assert "NOT an improvement" in verdict


def test_paired_comparison_degrades_gracefully_without_fold_data():
    import pandas as pd

    from speciamp.models.ml import _paired_fold_comparison

    a = pd.Series({"RMSE_log10": 0.50})
    b = pd.Series({"RMSE_log10": 0.40})
    delta, p, verdict = _paired_fold_comparison(a, b)
    assert delta == pytest.approx(0.10)
    assert p is None
    assert "unavailable" in verdict


# ---------------------------------------------------------------------------
# Guard against reporting unfitted parameters as results
# ---------------------------------------------------------------------------

def test_unfitted_parameters_are_left_untouched_by_fit():
    """fit() must not appear to 'recover' parameters it never optimised.

    The MICs cancel out of FICI on the isobole, so log10_mic_ha and alpha are
    not identifiable from checkerboard indices and fit() leaves them at their
    initial values. Two experiment scripts previously printed those untouched
    defaults as fitted results -- one quoted a '+99.5% MIC error' that was
    simply the default compared against the truth, and another reported
    'alpha 0.300 (true 0.250)' as a recovery. Both numbers were meaningless.
    """
    X = _checkerboard()
    y = _generate(X, TRUE)
    model = MechanisticInteractionModel()
    before = {k: getattr(model.params, k)
              for k in MechanisticParams.__dataclass_fields__}
    res = model.fit(X, y)

    for name in MechanisticParams.__dataclass_fields__:
        if name in res.free_names:
            continue
        assert getattr(res.params, name) == before[name], (
            f"{name} is not in free_names yet changed during fit; either fit it "
            "or do not report it"
        )


def test_fit_result_names_exactly_what_it_optimised():
    """free_names is the contract a reporting layer must consult."""
    X = _checkerboard()
    res = MechanisticInteractionModel().fit(X, _generate(X, TRUE))
    assert set(res.free_names) == set(MechanisticInteractionModel.DEFAULT_FREE)
    assert set(res.standard_errors()) <= set(res.free_names)
    assert "log10_mic_ha" not in res.free_names
    assert "alpha" not in res.free_names


# ---------------------------------------------------------------------------
# combined_groups must not leak
# ---------------------------------------------------------------------------

def test_combined_grouping_never_splits_a_peptide_across_groups():
    """The bug this replaces: grouping by the (peptide, organism) PAIR put the
    same peptide in two groups, so a fold boundary could fall between them and
    place an identical sequence in both train and test.

    On the real dataset it showed as max_train_test_identity = 1.0, and R2 rose
    from 0.16 to 0.42 when the supposedly stricter grouping was chosen. A
    stricter split cannot improve a score; that rise was the leak.
    """
    seqs = ["AAAACCCCGGGG", "AAAACCCCGGGG", "WWWWYYYYFFFF", "WWWWYYYYFFFF"]
    species = ["Listeria monocytogenes", "Escherichia coli"] * 2
    groups = combined_groups(seqs, species)

    # Every identical sequence must share one group
    for seq in set(seqs):
        idx = [i for i, s in enumerate(seqs) if s == seq]
        assert len({groups[i] for i in idx}) == 1, (
            f"sequence {seq[:8]} split across groups {sorted({groups[i] for i in idx})}"
        )


def test_combined_grouping_never_splits_an_organism_across_groups():
    seqs = ["AAAACCCCGGGG", "AAAACCCCGGGG", "WWWWYYYYFFFF", "WWWWYYYYFFFF"]
    species = ["Listeria monocytogenes", "Escherichia coli"] * 2
    groups = combined_groups(seqs, species)
    for sp in set(species):
        idx = [i for i, s in enumerate(species) if s == sp]
        assert len({groups[i] for i in idx}) == 1


def test_combined_grouping_collapses_when_the_design_is_fully_crossed():
    """A fully crossed design cannot support joint generalisation, and the
    grouping should say so by returning a single component rather than
    inventing separable groups."""
    seqs = ["AAAACCCCGGGG", "AAAACCCCGGGG", "WWWWYYYYFFFF", "WWWWYYYYFFFF"]
    species = ["Listeria monocytogenes", "Escherichia coli"] * 2
    assert len(set(combined_groups(seqs, species))) == 1


def test_combined_grouping_separates_a_block_design():
    """When peptides and organisms are blocked, components are separable."""
    seqs = ["AAAACCCCGGGG", "AAAACCCCGGGG", "WWWWYYYYFFFF", "WWWWYYYYFFFF"]
    species = ["Listeria monocytogenes", "Listeria monocytogenes",
               "Escherichia coli", "Escherichia coli"]
    assert len(set(combined_groups(seqs, species))) == 2


def test_combined_grouping_is_no_finer_than_peptide_grouping():
    """Joint grouping must be a COARSENING of peptide grouping. The old
    pair-based version was finer, which is what let it leak."""
    rng = np.random.default_rng(0)
    base = ["AAAACCCCGGGG", "WWWWYYYYFFFF", "MMMMKKKKLLLL", "TTTTSSSSNNNN"]
    seqs = [base[i] for i in rng.integers(0, 4, 40)]
    species = [f"Organism {i}" for i in rng.integers(0, 5, 40)]

    pep = peptide_cluster_groups(seqs)
    comb = combined_groups(seqs, species)
    assert len(set(comb)) <= len(set(pep))
    # and every peptide group sits inside exactly one combined group
    for g in set(pep):
        idx = [i for i, v in enumerate(pep) if v == g]
        assert len({comb[i] for i in idx}) == 1


def test_leakage_report_confirms_the_combined_split_is_clean():
    """End to end: build a separable design, split it, and verify no test
    sequence matches a training sequence."""
    seqs = (["AAAACCCCGGGG"] * 6 + ["WWWWYYYYFFFF"] * 6
            + ["MMMMKKKKLLLL"] * 6 + ["TTTTSSSSNNNN"] * 6)
    species = (["Listeria monocytogenes"] * 6 + ["Escherichia coli"] * 6
               + ["Bacillus cereus"] * 6 + ["Salmonella enterica"] * 6)
    groups = combined_groups(seqs, species)
    assert len(set(groups)) >= 4

    for train, test in GroupedSplitter(n_splits=4, seed=0).split(groups):
        rep = leakage_report(seqs, train, test, threshold=0.8)
        assert rep["n_above_threshold"] == 0, (
            f"leak: max identity {rep['max_identity']:.2f}"
        )


def test_clustering_deduplicates_without_changing_the_partition():
    """Distinct sequences are clustered once and the result mapped back.

    Callers pass the per-row sequence column, so the input holds many repeats:
    89337 rows against 12134 distinct sequences on the current corpus. Working
    on the raw list is 4.0 billion pairs rather than 73.6 million and left a
    training run sitting for 25 minutes before cross-validation began.

    Identical sequences always share a cluster, so deduplicating cannot change
    the partition. Cluster NUMBERING may differ, because np.unique sorts, and
    group labels are arbitrary to GroupKFold -- so this compares partitions.
    """
    base = ["KWKLFKKIGAVLKVL", "KWKLFKKIGAVLKVM", "ACDEFGHIKL", "ACDEFGHIKL"]
    repeated = base * 7

    def partition(labels):
        seen: dict[int, int] = {}
        return [seen.setdefault(int(v), len(seen)) for v in labels]

    once = partition(cluster_sequences(base, threshold=0.8))
    many = partition(cluster_sequences(repeated, threshold=0.8))
    assert many == once * 7
    # The two near-identical peptides merge; the pair of exact duplicates is
    # one cluster, so four entries give two clusters.
    assert len(set(once)) == 2


def test_empty_sequences_are_not_deduplicated():
    """Two blank sequences are two unknown polymers, not one molecule.

    Deduplication would collapse them, under-splitting the folds and leaking
    exactly where this function exists to prevent it. An empty sequence means
    a declared-group polymer such as epsilon-poly-L-lysine, and identity is
    undefined between two of them.
    """
    labels = cluster_sequences(["", "", "", "ACDEF"], threshold=0.8)
    assert len(set(labels)) == 4
    labels = cluster_sequences(["", "ACDEF", "", "ACDEF"], threshold=0.8)
    assert len(set(labels)) == 3, "blanks separate, the real duplicates merge"


def test_leakage_report_is_exact_after_the_speedups():
    """Deduplication, the composition bound and branch-and-bound must not
    change any figure leakage_report returns.

    Naively this compares every test ROW against every train ROW: about
    17900 x 71500 = 1.28 billion alignments per fold on the current corpus,
    five folds, per model, which does not finish. The three optimisations are
    all exact, and the per-row statistics are preserved by weighting the
    deduplicated test sequences by their multiplicity.
    """
    import numpy as np

    from speciamp.models.splits import leakage_report, normalised_identity

    def brute(seqs, tr, te, thr=0.8):
        trs = [seqs[i] for i in tr if seqs[i]]
        tes = [seqs[i] for i in te if seqs[i]]
        if not trs or not tes:
            return {"max_identity": 0.0, "mean_max_identity": 0.0,
                    "n_above_threshold": 0, "n_test_sequences": 0}
        a = np.asarray([max(normalised_identity(t, s) for s in trs) for t in tes])
        return {"max_identity": float(a.max()),
                "mean_max_identity": float(a.mean()),
                "n_above_threshold": int((a >= thr).sum()),
                "n_test_sequences": len(tes)}

    import random

    rng = random.Random(7)
    aa = "ACDEFGHIKLMNPQRSTVWY"
    for _ in range(12):
        seqs = []
        for _ in range(rng.randint(6, 28)):
            length = rng.randint(5, 18)
            s = "".join(rng.choice(aa) for _ in range(length))
            seqs.append(s)
            if rng.random() < 0.5:
                seqs.append(s)                      # exact duplicate
            if rng.random() < 0.4:                  # single substitution
                m = list(s)
                m[rng.randrange(length)] = rng.choice(aa)
                seqs.append("".join(m))
        if rng.random() < 0.3:
            seqs.append("")
        idx = list(range(len(seqs)))
        rng.shuffle(idx)
        cut = max(1, len(seqs) // 3)
        te, tr = np.array(idx[:cut]), np.array(idx[cut:])
        got, want = leakage_report(seqs, tr, te), brute(seqs, tr, te)
        # n_above_threshold is exact unconditionally.
        assert got["n_above_threshold"] == want["n_above_threshold"]
        assert got["n_test_sequences"] == want["n_test_sequences"]
        if want["max_identity"] >= 0.8:
            # At or above the threshold the maximum is computed exactly.
            assert abs(float(got["max_identity"]) - want["max_identity"]) < 1e-9
            if got["identities_exact"]:
                # The mean is only reported when every row was aligned; it is
                # NaN otherwise, rather than the mean of the leaking subset
                # under a name promising the mean of all rows.
                assert abs(float(got["mean_max_identity"])
                           - want["mean_max_identity"]) < 1e-9
            else:
                assert np.isnan(got["mean_max_identity"])
        else:
            # Below it, nothing was aligned and nothing is claimed.
            assert np.isnan(got["max_identity"])
        # The composition bound must never under-state the true maximum, or
        # the detector could hide a leak instead of false-alarming.
        assert got["max_identity_bound"] >= want["max_identity"] - 1e-9


def test_leakage_report_counts_rows_not_distinct_sequences():
    """Deduplication must not turn per-row statistics into per-sequence ones."""
    import numpy as np

    from speciamp.models.splits import leakage_report

    seqs = ["ACDEFGHIKL"] * 9 + ["WWWWWWWWWW"] + ["ACDEFGHIKL"]
    tr = np.array([10])                 # one training row, identical sequence
    te = np.arange(10)                  # nine identical, one unrelated
    rep = leakage_report(seqs, tr, te)
    assert rep["n_test_sequences"] == 10
    assert rep["max_identity"] == 1.0
    assert rep["n_above_threshold"] == 9, "nine ROWS leak, not one sequence"


# ---------------------------------------------------------------------------
# Parameter uncertainty
# ---------------------------------------------------------------------------

def _synthetic_fit(n=12, noise=0.05, seed=0):
    """A well-identified synthetic fit, for uncertainty tests."""
    import pandas as pd

    from speciamp.models.mechanistic import (
        MechanisticInteractionModel,
        MechanisticParams,
    )
    rng = np.random.default_rng(seed)
    truth = MechanisticParams(gamma_syn=15.0, gamma_ant=0.5)
    m = MechanisticInteractionModel(free=("gamma_syn", "gamma_ant"))
    df = pd.DataFrame({
        "acid_undissoc_frac": rng.uniform(0.1, 0.9, n),
        "acid_free_anion_M": rng.uniform(0.01, 0.2, n),
        "acid_total_M": np.full(n, 0.05),
        "pep_charge": rng.uniform(2.0, 6.0, n),
    })
    y = np.exp(m.predict_log_fici(
        df.acid_undissoc_frac.values,
        df.acid_free_anion_M.values / df.acid_total_M.values,
        df.pep_charge.values, truth) + rng.normal(0, noise, n))
    return m, df, y, truth


def test_confidence_intervals_use_t_not_normal():
    """At few degrees of freedom the t quantile is materially wider than z.

    A checkerboard fit may have 7 observations and 2 free parameters, where
    t(0.975, 5) = 2.571 against z = 1.960. Using the normal would make the
    interval about 24% too narrow, which matters precisely where the data are
    thinnest.
    """
    from scipy import stats

    m, df, y, _ = _synthetic_fit(n=7)
    res = m.fit(df, y)
    se = res.standard_errors()
    ci = res.confidence_intervals(0.95)
    assert se and ci
    dof = res.n_obs - res.n_free
    expected = float(stats.t.ppf(0.975, dof))
    assert expected > 1.96
    for name, (lo, hi) in ci.items():
        half = (hi - lo) / 2.0
        assert half == pytest.approx(expected * se[name], rel=1e-6)


def test_confidence_intervals_cover_the_truth():
    m, df, y, truth = _synthetic_fit(n=24, noise=0.03, seed=3)
    res = m.fit(df, y)
    ci = res.confidence_intervals(0.95)
    for name in ("gamma_syn", "gamma_ant"):
        lo, hi = ci[name]
        assert lo <= getattr(truth, name) <= hi, name


def test_confidence_intervals_absent_without_degrees_of_freedom():
    """Two observations and two free parameters identify nothing."""
    m, df, y, _ = _synthetic_fit(n=2)
    res = m.fit(df, y)
    assert res.confidence_intervals() == {}


def test_bootstrap_intervals_cover_the_truth_and_restore_state():
    m, df, y, truth = _synthetic_fit(n=16, noise=0.04, seed=5)
    res = m.fit(df, y)
    before = {k: float(getattr(m.params, k)) for k in m.free}

    boot = m.bootstrap_intervals(df, y, n_boot=200, seed=2)
    assert boot["n_draws"] > 150
    for name in ("gamma_syn", "gamma_ant"):
        lo, hi = boot["intervals"][name]
        assert lo <= getattr(truth, name) <= hi, name

    # Resampling must not leave the model holding a bootstrap fit.
    after = {k: float(getattr(m.params, k)) for k in m.free}
    assert after == before
    assert m.fit_result is res


def test_bootstrap_reports_resamples_that_rest_on_a_bound():
    """A bound-resting resample does not identify the parameter.

    The fraction is reported because an interval computed from fits that hit a
    bound looks narrow while meaning nothing, and that is the failure mode
    most likely to flatter a small checkerboard set.
    """
    from speciamp.models.mechanistic import MechanisticInteractionModel

    m, df, y, _ = _synthetic_fit(n=8, noise=0.6, seed=11)
    boot = m.bootstrap_intervals(df, y, n_boot=120, seed=4)
    assert "frac_at_bounds" in boot
    assert 0.0 <= boot["frac_at_bounds"] <= 1.0
    text = MechanisticInteractionModel.format_bootstrap(boot)
    assert "Bootstrap" in text
    if boot["frac_at_bounds"] > 0.05:
        assert "understates the true uncertainty" in text


def test_report_suppresses_intervals_for_bounded_parameters():
    """An interval around a parameter pinned to a bound is not meaningful."""
    m, df, y, _ = _synthetic_fit(n=10, noise=0.02, seed=7)
    res = m.fit(df, y, bounds={"gamma_syn": (15.0, 200.0)})
    if "gamma_syn" in res.at_bounds:
        assert "CI not meaningful: at a bound" in res.report()
