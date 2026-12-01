"""The re-analysis must agree with the full speciation solver.

The correction factor was first written as the ratio of undissociated
fractions at the thermodynamic and the conditional pKa. That is wrong
against a *measured* pH: an electrode reports activity, so the measured
value already carries gamma_H, which cancels out of the dissociation
ratio. The conditional pKa carries two activity coefficients and the
measured-pH form carries one, so the first version overstated every
factor by roughly a factor of two in the exponent.

Nothing in the suite compared the closed form against the solver, so the
error survived. These tests close that gap.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from speciamp.speciation import Solution, speciate_at_pH  # noqa: E402

from reanalysis import overestimate_factor  # noqa: E402

CASES = [
    ("lactic", 3.860, 5.2, 0.15),
    ("lactic", 3.860, 5.2, 0.30),
    ("acetic", 4.756, 5.3, 0.15),
    ("acetic", 4.756, 6.2, 0.34),
    ("propionic", 4.874, 4.8, 0.20),
]


@pytest.mark.parametrize("name,pka,pH,ionic_strength", CASES)
def test_closed_form_tracks_solver_and_stays_conservative(
    name: str, pka: float, pH: float, ionic_strength: float
) -> None:
    """Agrees with the solver to within 10%, and never exceeds it.

    The closed form assigns unit activity to the undissociated species,
    while the solver applies a Setschenow salting-out term, so the solver
    returns the slightly larger factor. The gap grows with ionic strength
    (about 2% at I = 0.15, 5% at I = 0.34). The inequality is the
    load-bearing part: the reported correction is a lower bound, which is
    what Section 3.5 claims.
    """
    corrected = speciate_at_pH(
        Solution.simple(name, activity_model="davies",
                        c_total_M=1e-3, nacl_M=ionic_strength),
        pH).undissociated(name)
    naive = speciate_at_pH(
        Solution.simple(name, activity_model="none",
                        c_total_M=1e-3, nacl_M=ionic_strength),
        pH).undissociated(name)
    closed = overestimate_factor(pka, pH, ionic_strength)
    assert closed == pytest.approx(naive / corrected, rel=0.10)
    assert closed <= naive / corrected


@pytest.mark.parametrize("name,pka,pH,ionic_strength", CASES)
def test_does_not_double_count_the_proton_coefficient(
    name: str, pka: float, pH: float, ionic_strength: float
) -> None:
    """Guards the specific regression: using the conditional pKa directly."""
    from speciamp.speciation.activity import conditional_pka

    def fraction(pk: float) -> float:
        return 1.0 / (1.0 + 10.0 ** (pH - pk))

    doubled = fraction(pka) / fraction(conditional_pka(pka, 0, ionic_strength))
    assert overestimate_factor(pka, pH, ionic_strength) < doubled


def test_factor_exceeds_unity_and_grows_with_ionic_strength() -> None:
    previous = 1.0
    for ionic_strength in (0.05, 0.10, 0.20, 0.40):
        factor = overestimate_factor(4.756, 5.3, ionic_strength)
        assert factor > previous
        previous = factor
