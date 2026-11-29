"""Tests for reported-number formatting."""

import math

import pytest

from speciamp.report import pct, pval, sig


@pytest.mark.parametrize(("x", "n", "want"), [
    (0.0602, 2, "0.060"),
    (0.0602, 1, "0.06"),
    (0.7228, 2, "0.72"),
    (0.3710, 2, "0.37"),
    (0.0558, 2, "0.056"),
    (15.047, 4, "15.05"),
    (12.575, 3, "12.6"),
    (0.5, 2, "0.50"),
    (1234.0, 2, "1200"),
    (0.0, 2, "0.0"),
    (-0.0602, 2, "-0.060"),
])
def test_sig_rounds_to_significant_figures(x, n, want):
    assert sig(x, n) == want


def test_sig_keeps_trailing_zeros_that_carry_precision():
    """Dropping the zero would understate the claim."""
    assert sig(0.1, 2) == "0.10"
    assert sig(0.1, 3) == "0.100"


def test_sig_handles_rounding_into_a_new_decade():
    """9.99 to two figures is 10, not 10.0, and 0.0999 is 0.10."""
    assert sig(9.99, 2) == "10"
    assert sig(0.0999, 2) == "0.10"
    assert sig(99.9, 2) == "100"


def test_sig_reports_missing_rather_than_a_number():
    assert sig(None) == "n/a"
    assert sig(float("nan")) == "n/a"
    assert sig(math.inf) == "inf"


def test_pval_reports_small_values_as_a_bound():
    """The exact figure of a tiny p belongs to the assumed tail, not the data."""
    assert pval(1e-12) == "<0.0001"
    assert pval(0.0022) == "0.0022"
    assert pval(0.0900) == "0.090"
    assert pval(0.5) == "0.50"
    assert pval(1.0) == ">0.999"
    assert pval(float("nan")) == "n/a"


def test_pct_defaults_to_whole_numbers():
    assert pct(19.26) == "19%"
    assert pct(-16.2, signed=True) == "-16%"
    assert pct(22.0, decimals=1) == "22.0%"
    assert pct(None) == "n/a"


def test_sig_uses_scientific_notation_outside_the_readable_window():
    """0.00000021 has to be counted digit by digit; 2.1e-07 does not."""
    assert sig(2.1e-7, 2) == "2.1e-07"
    assert sig(4.2e9, 2) == "4.2e+09"
    assert sig(0.0001, 2) == "0.00010"  # still inside the window


def test_interval_sets_precision_from_the_width():
    """An estimate is known no better than its interval is wide."""
    from speciamp.report import interval

    # Half-width 0.38, so two figures of it reach the second decimal.
    assert interval(15.047, 14.664, 15.431) == "15.05 [14.66, 15.43]"
    # Half-width 0.0145, two figures of which reach the third decimal.
    assert interval(0.4995, 0.485, 0.514) == "0.499 [0.485, 0.514]"


def test_interval_falls_back_to_the_estimate_when_bounds_are_missing():
    from speciamp.report import interval

    # Without a width there is no basis for choosing precision, so the
    # fallback is a documented default rather than the optimiser's digits.
    assert interval(15.047, None, None) == "15.0"
    assert interval(15.047, float("nan"), 15.4) == "15.0"
    assert interval(15.047, 15.047, 15.047) == "15.0"
