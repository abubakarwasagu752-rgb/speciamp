"""The Pitzer implementation is validated against measured data."""

from __future__ import annotations

import math

import pytest

from speciamp.speciation.activity import log_gamma
from speciamp.speciation.pitzer import SALTS, mean_activity_coefficient

#: Mean ionic activity coefficients of NaCl at 25 C (Robinson & Stokes 1959).
NACL_MEASURED = {
    0.1: 0.778, 0.2: 0.735, 0.3: 0.710,
    0.5: 0.681, 0.7: 0.667, 1.0: 0.657,
}


@pytest.mark.parametrize("molality,measured", sorted(NACL_MEASURED.items()))
def test_reproduces_measured_nacl(molality: float, measured: float) -> None:
    got = mean_activity_coefficient(molality, "NaCl")
    assert abs(got - measured) / measured < 0.01


def test_infinite_dilution_limit() -> None:
    assert mean_activity_coefficient(0.0) == 1.0
    assert mean_activity_coefficient(1e-9) == pytest.approx(1.0, abs=1e-4)


def test_monotonic_where_davies_is_not() -> None:
    """Davies turns at I = 0.395; Pitzer does not turn in the same range."""
    grid = [0.30, 0.35, 0.395, 0.45, 0.50, 0.60]
    pitzer = [mean_activity_coefficient(i) for i in grid]
    assert all(b < a for a, b in zip(pitzer, pitzer[1:])), pitzer
    davies = [10.0 ** log_gamma(1, i) for i in grid]
    assert any(b > a for a, b in zip(davies, davies[1:])), davies


@pytest.mark.parametrize("ionic_strength", [0.10, 0.20, 0.30, 0.40, 0.50])
def test_pitzer_correction_is_never_smaller_than_davies(
    ionic_strength: float,
) -> None:
    """The reported bias is a lower bound: Pitzer shifts pKa further."""
    shift_davies = 2.0 * log_gamma(1, ionic_strength)
    shift_pitzer = 2.0 * math.log10(mean_activity_coefficient(ionic_strength))
    assert abs(shift_pitzer) >= abs(shift_davies)


@pytest.mark.parametrize("name", sorted(SALTS))
def test_every_salt_is_physical(name: str) -> None:
    for ionic_strength in (0.05, 0.5, 1.0):
        gamma = mean_activity_coefficient(ionic_strength, name)
        assert 0.0 < gamma < 1.0
