"""Significant figures for reported quantities.

The precision of a reported number is a claim about how well it is known.
Writing an R-squared as 0.0602 asserts the fourth decimal place is
meaningful; across cross-validation folds that quantity moves in the second.
Carrying the optimiser's full output into the manuscript is the easiest way
to overstate what the data support, so every reported quantity goes through
one of these helpers and the choice of precision is made once, here, rather
than in each format string.

The rules:

- ``sig`` rounds to significant figures, not decimal places. A quantity known
  to two significant figures is 0.056 or 0.37 or 15, whatever its magnitude,
  and 2 is the default because most quantities in this project rest on tens
  to hundreds of observations.
- ``pval`` follows the usual convention: small p-values are reported as a
  bound rather than a value, because the exact figure of a tiny p is an
  artefact of the distributional assumption, not a measurement.
- ``pct`` defaults to no decimal places. A percentage derived from a few
  hundred records does not support a tenth of a percent, and 19% is both
  more honest and easier to read than 19.26%.

Where a difference between two close numbers is itself the point (two R
-squared values asserted to be indistinguishable, say) pass a higher ``n``
deliberately, so the extra precision is a decision on the page rather than
a default that nobody chose.
"""

from __future__ import annotations

import math

__all__ = ["interval", "pct", "pval", "sig"]

# Outside this window a plain decimal is unreadable: 0.00000021 has to be
# counted digit by digit, and 2.1e-07 does not.
SCI_LOW = -5
SCI_HIGH = 7


def sig(x: float | None, n: int = 2) -> str:
    """Format ``x`` to ``n`` significant figures.

    Trailing zeros required by the precision are kept, so two significant
    figures of 0.1 is "0.10": dropping the zero would understate what is
    being claimed. Integers large enough that ``n`` figures fall above the
    decimal point are shown without a decimal part.
    """
    if x is None:
        return "n/a"
    x = float(x)
    if math.isnan(x):
        return "n/a"
    if math.isinf(x):
        return "inf" if x > 0 else "-inf"
    if n < 1:
        raise ValueError("n must be at least 1")
    if x == 0.0:
        return f"{0.0:.{n - 1}f}"
    exp = math.floor(math.log10(abs(x)))
    if exp < SCI_LOW or exp >= SCI_HIGH:
        return f"{x:.{n - 1}e}"
    # Round at the last significant digit, which for a number larger than
    # 10**n sits above the decimal point: two figures of 1234 is 1200, and
    # formatting alone would leave all four digits standing.
    q = round(x, -(exp - n + 1))
    decimals = max(0, n - 1 - exp)
    # Rounding can carry into a new power of ten (0.0999 to 2 sf is 0.10,
    # but 9.99 to 2 sf is 10, not 10.0), so re-derive the exponent once.
    if decimals and abs(q) >= 10 ** (exp + 1):
        exp += 1
        decimals = max(0, n - 1 - exp)
    return f"{q:.{decimals}f}"


def pval(p: float | None, floor: float = 1e-4) -> str:
    """Format a p-value.

    Below ``floor`` the value is reported as a bound. The exact magnitude of
    a very small p-value is determined by the tail of the assumed
    distribution rather than by the data, so quoting it would claim
    precision that belongs to the model, not the measurement.
    """
    if p is None:
        return "n/a"
    p = float(p)
    if math.isnan(p):
        return "n/a"
    if p < floor:
        return f"<{sig(floor, 1)}"
    if p > 0.999:
        return ">0.999"
    return sig(p, 2)


def pct(x: float | None, decimals: int = 0, signed: bool = False) -> str:
    """Format ``x`` as a percentage, where ``x`` is already in percent."""
    if x is None:
        return "n/a"
    x = float(x)
    if math.isnan(x):
        return "n/a"
    flag = "+" if signed else ""
    return f"{x:{flag}.{decimals}f}%"


def interval(value: float | None, lo: float | None, hi: float | None,
             n: int = 2) -> str:
    """Format an estimate and its interval at one consistent precision.

    The width of the interval is what is known about the estimate, so it sets
    the precision of all three numbers: an estimate written to four figures
    beside a bound written to three invites the reader to believe the estimate
    is the better determined of the two. The half-width is taken to ``n``
    significant figures and the estimate and bounds are then shown to the same
    number of decimal places.

    Returns the estimate alone when either bound is missing or the width is
    degenerate, since an interval is not something to invent. In that case
    there is no basis for choosing a precision either, so the estimate is
    shown to ``n + 1`` significant figures as a documented default rather
    than at whatever precision the optimiser happened to return.
    """
    if value is None or lo is None or hi is None:
        return sig(value, n + 1)
    value, lo, hi = float(value), float(lo), float(hi)
    if any(math.isnan(v) for v in (value, lo, hi)):
        return sig(value, n + 1)
    half = abs(hi - lo) / 2.0
    if half <= 0 or math.isinf(half):
        return sig(value, n + 1)
    exp = math.floor(math.log10(half))
    if exp < SCI_LOW or exp >= SCI_HIGH:
        return f"{value:.{n - 1}e} [{lo:.{n - 1}e}, {hi:.{n - 1}e}]"
    decimals = max(0, n - 1 - exp)
    return (f"{value:.{decimals}f} "
            f"[{lo:.{decimals}f}, {hi:.{decimals}f}]")
