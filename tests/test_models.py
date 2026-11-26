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
    FICI_ANTAGONISM,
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


def test_combined_groups_are_finer_than_either_alone():
    seqs = ["AAAACCCC", "AAAACCCC", "WWWWYYYY", "WWWWYYYY"]
    species = ["Listeria monocytogenes", "Escherichia coli"] * 2
    pep = len(set(peptide_cluster_groups(seqs)))
    org = len(set(organism_groups(species)))
    both = len(set(combined_groups(seqs, species)))
    assert both >= max(pep, org)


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
    seqs = ["AAAACCCCGGGG", "WWWWYYYYFFFF"]
    rep = leakage_report(seqs, np.array([0]), np.array([1]), threshold=0.8)
    assert rep["max_identity"] < 0.8
    assert rep["n_above_threshold"] == 0


# ---------------------------------------------------------------------------
# FICI conventions
# ---------------------------------------------------------------------------

def test_fici_classification_thresholds():
    got = classify_fici(np.array([0.1, FICI_SYNERGY, 1.0, 2.0,
                                  FICI_ANTAGONISM, 8.0]))
    assert list(got) == ["synergy", "synergy", "indifference",
                         "indifference", "indifference", "antagonism"]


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


TRUE = MechanisticParams(log10_mic_p_ref=-5.0, alpha=0.25, log10_mic_ha=-2.3,
                         gamma_syn=1.8, gamma_ant=0.6, z_ref=3.0)


def test_model_recovers_known_parameters():
    """The central regression test for the fitting routine.

    Generate data from known parameters, fit, and require recovery. This
    caught both of the real bugs in this module: bounds too narrow for molar
    units, and an unidentifiable design.
    """
    X = _checkerboard()
    y = _generate(X, TRUE)
    m = MechanisticInteractionModel()
    res = m.fit(X, y)

    assert res.success
    assert res.r2 > 0.95, f"R2 only {res.r2:.3f}"
    assert not res.at_bounds, f"parameters clipped at bounds: {res.at_bounds}"

    for name, tol in [("log10_mic_p_ref", 0.15), ("alpha", 0.05),
                      ("log10_mic_ha", 0.15), ("gamma_syn", 0.4),
                      ("gamma_ant", 0.25)]:
        got, want = getattr(res.params, name), getattr(TRUE, name)
        assert abs(got - want) < tol, f"{name}: fitted {got:.3f} vs true {want:.3f}"


def test_recovery_is_robust_to_higher_noise():
    X = _checkerboard()
    y = _generate(X, TRUE, noise=0.30, seed=3)
    res = MechanisticInteractionModel().fit(X, y)
    assert res.r2 > 0.85
    assert abs(res.params.alpha - TRUE.alpha) < 0.12


def test_zero_interaction_is_recovered_as_zero():
    """If the data are purely additive, both mechanism terms must fit to zero.

    This is what protects against claiming synergy that is not there.
    """
    X = _checkerboard()
    truth = MechanisticParams(log10_mic_p_ref=-5.0, alpha=0.25,
                              log10_mic_ha=-2.3, gamma_syn=0.0, gamma_ant=0.0)
    y = _generate(X, truth, noise=0.05, seed=5)
    res = MechanisticInteractionModel().fit(X, y)
    assert res.params.gamma_syn < 0.15
    assert res.params.gamma_ant < 0.15


def test_narrow_bounds_are_flagged_not_hidden():
    """A clipped fit must announce itself.

    Before this guard existed, a bound of -4 on a true value of -5 produced a
    confident-looking report with R2 = 0.04 and no indication of why.
    """
    X = _checkerboard()
    y = _generate(X, TRUE)
    m = MechanisticInteractionModel()
    res = m.fit(X, y, bounds={"log10_mic_p_ref": (-4.0, 4.0)})
    assert "log10_mic_p_ref" in res.at_bounds
    assert "resting on a bound" in res.report()


def test_fixed_peptide_concentration_still_identifies_the_parameters():
    """Varying peptide concentration is NOT required for identifiability.

    Worth pinning, because the intuition runs the other way. Even at a single
    peptide concentration, MIC_P is identified because peptide charge varies
    across peptides and across pH, and the model ties potency to charge
    through alpha. Design effort is therefore better spent spanning pH and
    peptides than on extra concentration levels.
    """
    X = _checkerboard(n_pep_conc=1)
    res = MechanisticInteractionModel().fit(X, _generate(X, TRUE))
    assert res.r2 > 0.95
    assert abs(res.params.log10_mic_p_ref - TRUE.log10_mic_p_ref) < 0.15
    assert abs(res.params.alpha - TRUE.alpha) < 0.05


def test_degenerate_design_with_constant_charge_is_not_identifiable():
    """The genuine degenerate case: one peptide at one pH.

    Then pep_charge is constant, so log10_mic_p_ref and alpha are perfectly
    confounded -- only their combination is determined. The fit must expose
    that through a rank-deficient Jacobian (no standard errors) rather than
    reporting confident values for both.
    """
    conds, pep_conc = [], []
    for c in [0.005, 0.01, 0.02, 0.05, 0.1]:
        for pc in np.geomspace(2e-7, 5e-6, 6):
            conds.append(Condition(peptide="nisin_A", acid="lactic", pH=5.5,
                                   acid_total_M=c, fraction_as_salt=0.5,
                                   target_group="gram_positive"))
            pep_conc.append(float(pc))
    X = featurise(conds, warn_unverified=False)
    X["pep_conc_M"] = pep_conc
    assert X["pep_charge"].nunique() == 1, "charge must be constant for this test"

    res = MechanisticInteractionModel().fit(X, _generate(X, TRUE))
    se = res.standard_errors()
    confounded_resolved = (
        bool(se)
        and se.get("alpha", np.inf) < 0.05
        and se.get("log10_mic_p_ref", np.inf) < 0.05
    )
    assert not confounded_resolved, (
        "model reported tight errors on two perfectly confounded parameters"
    )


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
    X = _checkerboard().head(8)
    y = _generate(X, TRUE)[:8]
    res = MechanisticInteractionModel().fit(X, y)
    assert "exploratory" in res.report()


# ---------------------------------------------------------------------------
# Model behaviour
# ---------------------------------------------------------------------------

def test_higher_charge_lowers_peptide_mic_when_alpha_positive():
    m = MechanisticInteractionModel(
        params=MechanisticParams(alpha=0.3, log10_mic_p_ref=-5.0))
    mics = m.mic_peptide(np.array([1.0, 3.0, 6.0]))
    assert mics[0] > mics[1] > mics[2]


def test_acid_mic_diverges_as_undissociated_fraction_vanishes():
    """Above ~2 pH units over the pKa, no attainable acid concentration
    inhibits. The model must reproduce that, not extrapolate smoothly."""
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
    assert set(resp["interpretation"]) <= {"synergy", "indifference", "antagonism"}


def test_optimal_ph_lies_inside_the_search_grid():
    m = MechanisticInteractionModel(params=TRUE)
    grid = np.linspace(3.5, 7.5, 41)
    ph, fici = m.optimal_pH("nisin_A", "lactic", 1e-6, 0.05, ph_grid=grid,
                            fraction_as_salt=0.5, target_group="gram_positive")
    assert grid[0] <= ph <= grid[-1]
    resp = m.ph_response("nisin_A", "lactic", grid, 1e-6, 0.05,
                         fraction_as_salt=0.5, target_group="gram_positive")
    assert fici == pytest.approx(resp["fici"].min())


def test_synergy_term_lowers_fici():
    """gamma_syn must reduce FICI relative to pure additivity."""
    X = _checkerboard().head(50)
    base = MechanisticInteractionModel(
        params=MechanisticParams(**{**TRUE.__dict__, "gamma_syn": 0.0,
                                    "gamma_ant": 0.0}))
    syn = MechanisticInteractionModel(
        params=MechanisticParams(**{**TRUE.__dict__, "gamma_syn": 2.0,
                                    "gamma_ant": 0.0}))
    args = (X["pep_conc_M"].to_numpy(), X["acid_undissoc_M"].to_numpy(),
            X["acid_free_anion_M"].to_numpy(), X["acid_undissoc_frac"].to_numpy(),
            X["pep_charge"].to_numpy(), X["acid_total_M"].to_numpy())
    assert np.all(syn.predict_fici(*args) <= base.predict_fici(*args) + 1e-12)


def test_antagonism_term_raises_fici():
    X = _checkerboard().head(50)
    base = MechanisticInteractionModel(
        params=MechanisticParams(**{**TRUE.__dict__, "gamma_syn": 0.0,
                                    "gamma_ant": 0.0}))
    ant = MechanisticInteractionModel(
        params=MechanisticParams(**{**TRUE.__dict__, "gamma_syn": 0.0,
                                    "gamma_ant": 2.0}))
    args = (X["pep_conc_M"].to_numpy(), X["acid_undissoc_M"].to_numpy(),
            X["acid_free_anion_M"].to_numpy(), X["acid_undissoc_frac"].to_numpy(),
            X["pep_charge"].to_numpy(), X["acid_total_M"].to_numpy())
    assert np.all(ant.predict_fici(*args) >= base.predict_fici(*args) - 1e-12)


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
