"""Activity-coefficient models and ionic-strength corrections.

Why this matters for the paper
------------------------------
Published growth/no-growth models (e.g. the undissociated-acid term of Nyhan
et al. 2018) apply Henderson-Hasselbalch with *thermodynamic* pKa values and
ignore ionic strength. In a real food matrix I is 0.05-0.5 M, which shifts the
conditional pKa of a monoprotic carboxylic acid by roughly -0.1 to -0.2 units
and the second/third steps of citric acid by considerably more because the
charge product is larger. That translates directly into a systematic error in
the predicted undissociated-acid concentration -- the very quantity those
models use as the inhibitory driver. Correcting it is one of the mechanistic
contributions of this work.

Models implemented
------------------
``davies``   : Davies equation, valid to I ~= 0.5 M. Default.
``dh_ext``   : Extended Debye-Huckel (Kielland ion-size parameters), I <~ 0.1 M.
``dh_limit`` : Debye-Huckel limiting law, I <~ 0.01 M. Mostly for teaching/tests.
``none``     : All activity coefficients = 1 (reproduces the naive literature
               treatment, used as the ablation baseline in the manuscript).
"""

from __future__ import annotations

import numpy as np

from .constants import DH_A_25C, DH_B_25C, R_GAS, T_REF

ActivityModel = str
VALID_MODELS = ("davies", "dh_ext", "dh_limit", "none")

# Davies empirical coefficient. 0.3 is the classical value (Davies 1962);
# 0.2 is sometimes preferred for mixed electrolytes.
DAVIES_B = 0.3


def debye_huckel_A(temperature_K: float = T_REF) -> float:
    """Temperature-dependent Debye-Huckel A parameter for water.

    Uses the standard correlation A ~ (eps*T)^(-3/2); we scale the well-known
    25 degC value by the dielectric constant and temperature of water. Accurate
    to ~1% over 0-60 degC, which covers all food-processing conditions of
    interest (chilled storage through pasteurisation hold).
    """
    t_c = temperature_K - 273.15
    # Dielectric constant of water (Malmberg & Maryott 1956), 0-100 degC.
    eps = 87.740 - 0.40008 * t_c + 9.398e-4 * t_c**2 - 1.410e-6 * t_c**3
    eps_ref = 78.38  # at 25 degC from the same correlation
    return DH_A_25C * (eps_ref * T_REF / (eps * temperature_K)) ** 1.5


def log_gamma(
    charge: int,
    ionic_strength: float,
    model: ActivityModel = "davies",
    a_kielland: float = 4.0,
    temperature_K: float = T_REF,
) -> float:
    """log10 of the activity coefficient of an ion of given charge.

    Parameters
    ----------
    charge
        Formal charge z of the ion. z=0 returns 0.0 (see ``log_gamma_neutral``
        for salting-out of neutral species).
    ionic_strength
        I in mol/L.
    model
        One of ``VALID_MODELS``.
    a_kielland
        Effective hydrated ion diameter in Angstrom; only used by ``dh_ext``.
    temperature_K
        Absolute temperature.
    """
    if model == "none" or charge == 0:
        return 0.0
    if ionic_strength <= 0:
        return 0.0
    if model not in VALID_MODELS:
        raise ValueError(f"model must be one of {VALID_MODELS}, got {model!r}")

    A = debye_huckel_A(temperature_K)
    z2 = float(charge) ** 2
    sqrt_I = np.sqrt(ionic_strength)

    if model == "dh_limit":
        return -A * z2 * sqrt_I
    if model == "dh_ext":
        return -A * z2 * sqrt_I / (1.0 + DH_B_25C * a_kielland * sqrt_I)
    # davies
    return -A * z2 * (sqrt_I / (1.0 + sqrt_I) - DAVIES_B * ionic_strength)


def log_gamma_neutral(
    ionic_strength: float,
    setschenow: float = 0.0,
    model: ActivityModel = "davies",
) -> float:
    """log10 activity coefficient of a neutral species (salting-out).

    Follows the Setschenow relation log(gamma) = k_s * I. For short-chain
    carboxylic acids k_s is small but non-zero; it matters at the high salt
    levels used in cured meat and cheese brines, where it *raises* the activity
    of the undissociated acid and therefore its membrane-permeant driving
    force.
    """
    if model == "none" or ionic_strength <= 0:
        return 0.0
    return setschenow * ionic_strength


def conditional_pka(
    pka_thermo: float,
    z_protonated: int,
    ionic_strength: float,
    model: ActivityModel = "davies",
    a_kielland: float = 4.0,
    temperature_K: float = T_REF,
    setschenow: float = 0.0,
) -> float:
    """Convert a thermodynamic pKa to a conditional (concentration) pKa.

    For the dissociation step  HA^z  <->  H+  +  A^(z-1):

        Ka_thermo = (gamma_H [H]) (gamma_A [A]) / (gamma_HA [HA])
        Ka_cond   = [H][A]/[HA] = Ka_thermo * gamma_HA / (gamma_H gamma_A)

    hence

        pKa_cond = pKa_thermo + log10(gamma_H) + log10(gamma_A)
                              - log10(gamma_HA)

    Parameters
    ----------
    pka_thermo
        Thermodynamic pKa at I = 0.
    z_protonated
        Charge of the *protonated* (reactant) species HA^z.
    """
    if model == "none":
        return pka_thermo
    z_deprot = z_protonated - 1

    lg_H = log_gamma(1, ionic_strength, model, 9.0, temperature_K)
    if z_deprot == 0:
        lg_A = log_gamma_neutral(ionic_strength, setschenow, model)
    else:
        lg_A = log_gamma(z_deprot, ionic_strength, model, a_kielland, temperature_K)
    if z_protonated == 0:
        lg_HA = log_gamma_neutral(ionic_strength, setschenow, model)
    else:
        lg_HA = log_gamma(z_protonated, ionic_strength, model, a_kielland, temperature_K)

    return pka_thermo + lg_H + lg_A - lg_HA


def vant_hoff_pka(
    pka_ref: float,
    dH_kJ_per_mol: float | None,
    temperature_K: float,
    t_ref_K: float = T_REF,
) -> float:
    """Temperature-correct a pKa with the van 't Hoff relation.

    ln(K2/K1) = -dH/R * (1/T2 - 1/T1)

    Returns ``pka_ref`` unchanged when ``dH_kJ_per_mol`` is None, so acids with
    no tabulated enthalpy degrade gracefully rather than silently fabricating a
    correction.
    """
    if dH_kJ_per_mol is None or abs(temperature_K - t_ref_K) < 1e-9:
        return pka_ref
    ln_ratio = -(dH_kJ_per_mol / R_GAS) * (1.0 / temperature_K - 1.0 / t_ref_K)
    return pka_ref - ln_ratio / np.log(10.0)


def pkw(temperature_K: float = T_REF, ionic_strength: float = 0.0,
        model: ActivityModel = "davies") -> float:
    """Ion product of water, temperature- and ionic-strength-corrected.

    Temperature dependence from the Harned & Owen correlation; the ionic
    strength correction follows the same activity reasoning as
    ``conditional_pka`` with dH(ionisation of water) implicit in the fit.
    """
    t = temperature_K
    # Harned & Owen / Bandura & Lvov simplified form, 0-60 degC
    pkw_t = 4470.99 / t - 6.0875 + 0.01706 * t
    if model == "none" or ionic_strength <= 0:
        return pkw_t
    lg_H = log_gamma(1, ionic_strength, model, 9.0, t)
    lg_OH = log_gamma(-1, ionic_strength, model, 3.5, t)
    return pkw_t + lg_H + lg_OH
