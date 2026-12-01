"""Pitzer ion-interaction activity coefficients for a 1:1 background salt.

The Davies equation is a one-parameter extension of Debye-Huckel and is
conventionally trusted to I = 0.5 mol/L. The upper end of the food-relevant
band sits at that limit, so the question arises whether the reported bias is
an artefact of using Davies there. This module answers it by computing the
same quantity with the Pitzer ion-interaction model, which is valid to
several molal.

Full Pitzer treatment of the acid anions themselves is not attempted:
beta/C parameters are unavailable for most of the nineteen acids. What is
computed is the mean activity coefficient of the dominant background
electrolyte, which is what sets the correction's magnitude.

Parameters are the standard 25 C values (Pitzer 1991; Harvie, Moller &
Weare 1984).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

A_PHI = 0.3915  #: Debye-Huckel osmotic coefficient slope, kg^0.5 mol^-0.5
B_PITZER = 1.2  #: universal, kg^0.5 mol^-0.5
ALPHA = 2.0  #: universal for 1:1 electrolytes, kg^0.5 mol^-0.5


@dataclass(frozen=True)
class Pitzer11:
    """Single-salt Pitzer parameters for a 1:1 electrolyte."""

    name: str
    beta0: float
    beta1: float
    cphi: float


#: Background electrolytes relevant to food matrices.
SALTS = {
    "NaCl": Pitzer11("NaCl", 0.0765, 0.2664, 0.00127),
    "KCl": Pitzer11("KCl", 0.04835, 0.2122, -0.00084),
    "NaAc": Pitzer11("sodium acetate", 0.1426, 0.3237, -0.00629),
}


def _f_gamma(ionic_strength: float) -> float:
    sqrt_i = math.sqrt(ionic_strength)
    return -A_PHI * (
        sqrt_i / (1.0 + B_PITZER * sqrt_i)
        + (2.0 / B_PITZER) * math.log1p(B_PITZER * sqrt_i)
    )


def _b_gamma(salt: Pitzer11, ionic_strength: float) -> float:
    x = ALPHA * math.sqrt(ionic_strength)
    bracket = 1.0 - (1.0 + x - 0.5 * x * x) * math.exp(-x)
    return 2.0 * salt.beta0 + (2.0 * salt.beta1 / (x * x)) * bracket


def mean_activity_coefficient(
    ionic_strength: float, salt: str | Pitzer11 = "NaCl"
) -> float:
    """Mean ionic activity coefficient of a 1:1 salt at ``ionic_strength``.

    For a 1:1 electrolyte molality equals ionic strength, so the molality
    argument of the Pitzer expansion is the ionic strength itself.
    """
    if ionic_strength <= 0.0:
        return 1.0
    params = SALTS[salt] if isinstance(salt, str) else salt
    m = ionic_strength
    ln_gamma = (
        _f_gamma(ionic_strength)
        + m * _b_gamma(params, ionic_strength)
        + m * m * 1.5 * params.cphi
    )
    return math.exp(ln_gamma)
