"""pH-dependent ionization and charge of antimicrobial peptides.

The whole premise of this project is that peptide and acid *co-titrate*: at the
pH where a weak acid is maximally permeant (low pH, mostly undissociated), a
histidine-containing peptide is also maximally protonated and therefore most
cationic. Modelling only the acid's speciation, as the predictive-microbiology
literature does, throws away half of the pH dependence.

This module provides the peptide half: net charge, charge density, isoelectric
point, and the interfacial charge correction that matters when a cationic
peptide approaches an anionic bacterial membrane.

Non-standard residues
---------------------
The food-relevant peptides are mostly lantibiotics, which contain dehydrated
and thioether-bridged residues that standard charge calculators get wrong.
Nisin's cysteines are locked into lanthionine rings and contribute no
ionizable thiol; epsilon-poly-L-lysine is polymerised through the alpha-carboxyl
and epsilon-amino groups, leaving every alpha-amino group free. Both cases are
handled explicitly rather than silently mis-counted.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import brentq

# ---------------------------------------------------------------------------
# pKa scales
# ---------------------------------------------------------------------------
# Each scale maps an ionizable group to its pKa. "n_term"/"c_term" are the free
# alpha-amino and alpha-carboxyl termini.

PKA_SCALES: dict[str, dict[str, float]] = {
    # EMBOSS (Rice et al. 2000), the default used by most peptide tools
    "emboss": {
        "n_term": 8.6, "c_term": 3.6,
        "K": 10.8, "R": 12.5, "H": 6.5,
        "D": 3.9, "E": 4.1, "C": 8.5, "Y": 10.1,
    },
    # Bjellqvist et al. 1993/1994, calibrated on 2-D gel isoelectric focusing
    "bjellqvist": {
        "n_term": 7.5, "c_term": 3.55,
        "K": 10.0, "R": 12.0, "H": 5.98,
        "D": 4.05, "E": 4.45, "C": 9.0, "Y": 10.0,
    },
    # Nozaki & Tanford 1967, model-compound values; closest to free amino acids
    "tanford": {
        "n_term": 7.5, "c_term": 3.8,
        "K": 10.4, "R": 12.0, "H": 6.3,
        "D": 4.0, "E": 4.4, "C": 9.5, "Y": 9.6,
    },
    # Thurlkill et al. 2006, measured in unfolded proteins; best for short
    # unstructured peptides, which most AMPs are in bulk solution.
    "thurlkill": {
        "n_term": 8.0, "c_term": 3.67,
        "K": 10.5, "R": 12.0, "H": 6.54,
        "D": 3.67, "E": 4.25, "C": 8.55, "Y": 9.84,
    },
}

CATIONIC_GROUPS = {"K", "R", "H", "n_term"}
ANIONIC_GROUPS = {"D", "E", "C", "Y", "c_term"}

STANDARD_AA = set("ACDEFGHIKLMNPQRSTVWY")

# ---------------------------------------------------------------------------
# Hydrophobicity scales
# ---------------------------------------------------------------------------

KYTE_DOOLITTLE = {
    "A": 1.8, "R": -4.5, "N": -3.5, "D": -3.5, "C": 2.5, "Q": -3.5, "E": -3.5,
    "G": -0.4, "H": -3.2, "I": 4.5, "L": 3.8, "K": -3.9, "M": 1.9, "F": 2.8,
    "P": -1.6, "S": -0.8, "T": -0.7, "W": -0.9, "Y": -1.3, "V": 4.2,
}

# Eisenberg consensus scale, used for the hydrophobic moment
EISENBERG = {
    "A": 0.62, "R": -2.53, "N": -0.78, "D": -0.90, "C": 0.29, "Q": -0.85,
    "E": -0.74, "G": 0.48, "H": -0.40, "I": 1.38, "L": 1.06, "K": -1.50,
    "M": 0.64, "F": 1.19, "P": 0.12, "S": -0.18, "T": -0.05, "W": 0.81,
    "Y": 0.26, "V": 1.08,
}

# Wimley-White interfacial hydrophobicity (kcal/mol, favourable = negative)
WIMLEY_WHITE_INTERFACE = {
    "A": 0.17, "R": 0.81, "N": 0.42, "D": 1.23, "C": -0.24, "Q": 0.58,
    "E": 2.02, "G": 0.01, "H": 0.96, "I": -0.31, "L": -0.56, "K": 0.99,
    "M": -0.23, "F": -1.13, "P": 0.45, "S": 0.13, "T": 0.14, "W": -1.85,
    "Y": -0.94, "V": 0.07,
}

MW_RESIDUE = {
    "A": 71.0788, "R": 156.1875, "N": 114.1038, "D": 115.0886, "C": 103.1388,
    "Q": 128.1307, "E": 129.1155, "G": 57.0519, "H": 137.1411, "I": 113.1594,
    "L": 113.1594, "K": 128.1741, "M": 131.1926, "F": 147.1766, "P": 97.1167,
    "S": 87.0782, "T": 101.1051, "W": 186.2132, "Y": 163.1760, "V": 99.1326,
}
WATER_MW = 18.0153


# ---------------------------------------------------------------------------
# Peptide description
# ---------------------------------------------------------------------------

@dataclass
class Peptide:
    """An antimicrobial peptide with optional non-standard chemistry.

    Parameters
    ----------
    name
        Identifier used in the dataset.
    sequence
        One-letter sequence. For lantibiotics this is the *unmodified*
        propeptide sequence; post-translational modifications are declared
        separately so the charge calculation stays correct.
    blocked_cys
        Indices (0-based) of cysteines locked into thioether bridges
        (lanthionine / methyllanthionine). These lose their ionizable thiol.
    c_term_amidated
        True if the C-terminus is amidated, removing the terminal carboxylate.
    n_term_blocked
        True if the N-terminus is acylated or otherwise blocked.
    extra_cationic
        Additional ionizable cationic groups as (count, pKa) pairs. Used for
        epsilon-poly-L-lysine, whose alpha-amino groups are all free.
    extra_anionic
        Additional ionizable anionic groups as (count, pKa) pairs.
    is_polymer
        Marks non-ribosomal homopolymers where ``sequence`` is a repeat unit.
    """

    name: str
    sequence: str = ""
    blocked_cys: tuple[int, ...] = ()
    c_term_amidated: bool = False
    n_term_blocked: bool = False
    extra_cationic: tuple[tuple[int, float], ...] = ()
    extra_anionic: tuple[tuple[int, float], ...] = ()
    is_polymer: bool = False
    n_repeats: int = 1
    n_residues_explicit: int | None = None
    notes: str = ""
    source: str = ""
    uniprot: str | None = None
    sequence_verified: bool = False

    def __post_init__(self) -> None:
        self.sequence = self.sequence.upper().strip()
        bad = set(self.sequence) - STANDARD_AA
        if bad:
            raise ValueError(
                f"{self.name}: non-standard letters {sorted(bad)} in sequence; "
                "declare modifications via blocked_cys/extra_* instead"
            )
        for i in self.blocked_cys:
            if not 0 <= i < len(self.sequence):
                raise ValueError(f"{self.name}: blocked_cys index {i} out of range")
            if self.sequence[i] != "C":
                raise ValueError(
                    f"{self.name}: blocked_cys index {i} is "
                    f"{self.sequence[i]!r}, not C"
                )

    @property
    def length(self) -> int:
        if self.n_residues_explicit is not None:
            return self.n_residues_explicit
        return len(self.sequence) * (self.n_repeats if self.is_polymer else 1)

    def composition(self) -> dict[str, int]:
        """Residue counts, accounting for polymer repeats."""
        mult = self.n_repeats if self.is_polymer else 1
        return {aa: self.sequence.count(aa) * mult for aa in sorted(set(self.sequence))}

    def ionizable_groups(self) -> tuple[list[tuple[int, float]], list[tuple[int, float]]]:
        """Return (cationic, anionic) group lists as (count, pKa_key_or_value).

        pKa values are resolved later against the chosen scale; group keys are
        returned as residue letters where a scale lookup applies, and as raw
        floats for declared extras.
        """
        raise NotImplementedError  # resolved inside net_charge for scale access

    def molecular_weight(self) -> float:
        """Average molecular weight in Da (modifications ignored except water)."""
        mult = self.n_repeats if self.is_polymer else 1
        mw = sum(MW_RESIDUE[a] for a in self.sequence) * mult + WATER_MW
        if self.c_term_amidated:
            mw += 0.985  # -OH -> -NH2
        return mw


def _group_counts(pep: Peptide, scale: dict[str, float]):
    """Resolve a peptide into (cationic, anionic) lists of (count, pKa)."""
    mult = pep.n_repeats if pep.is_polymer else 1
    seq = pep.sequence

    n_his = seq.count("H") * mult
    n_lys = seq.count("K") * mult
    n_arg = seq.count("R") * mult
    n_asp = seq.count("D") * mult
    n_glu = seq.count("E") * mult
    n_tyr = seq.count("Y") * mult
    n_cys = (seq.count("C") - len(pep.blocked_cys)) * mult
    n_cys = max(n_cys, 0)

    cationic: list[tuple[int, float]] = [
        (n_lys, scale["K"]),
        (n_arg, scale["R"]),
        (n_his, scale["H"]),
    ]
    if not pep.n_term_blocked:
        cationic.append((1, scale["n_term"]))
    cationic.extend(pep.extra_cationic)

    anionic: list[tuple[int, float]] = [
        (n_asp, scale["D"]),
        (n_glu, scale["E"]),
        (n_cys, scale["C"]),
        (n_tyr, scale["Y"]),
    ]
    if not pep.c_term_amidated:
        anionic.append((1, scale["c_term"]))
    anionic.extend(pep.extra_anionic)

    cationic = [(n, p) for n, p in cationic if n > 0]
    anionic = [(n, p) for n, p in anionic if n > 0]
    return cationic, anionic


def net_charge(
    pep: Peptide,
    pH: float | np.ndarray,
    scale: str = "thurlkill",
) -> float | np.ndarray:
    """Net formal charge of the peptide at a given pH.

    Z(pH) = sum_cat n_i / (1 + 10^(pH - pKa_i))
          - sum_an  n_j / (1 + 10^(pKa_j - pH))

    Vectorised over ``pH``.
    """
    if scale not in PKA_SCALES:
        raise ValueError(f"unknown pKa scale {scale!r}; have {list(PKA_SCALES)}")
    s = PKA_SCALES[scale]
    cat, an = _group_counts(pep, s)
    ph = np.asarray(pH, dtype=float)

    z = np.zeros_like(ph)
    for n, pk in cat:
        z += n / (1.0 + np.power(10.0, ph - pk))
    for n, pk in an:
        z -= n / (1.0 + np.power(10.0, pk - ph))
    return float(z) if np.isscalar(pH) or ph.ndim == 0 else z


def isoelectric_point(pep: Peptide, scale: str = "thurlkill") -> float:
    """pH at which net charge is zero.

    Returns NaN for peptides with no anionic groups at all (e.g. epsilon-PL),
    where the charge never crosses zero within the aqueous pH window -- a
    physically meaningful answer rather than a spurious root.
    """
    lo, hi = 0.0, 14.0
    f_lo, f_hi = net_charge(pep, lo, scale), net_charge(pep, hi, scale)
    if f_lo * f_hi > 0:
        return float("nan")
    return float(brentq(lambda p: net_charge(pep, p, scale), lo, hi, xtol=1e-6))


def charge_density(pep: Peptide, pH: float, scale: str = "thurlkill") -> float:
    """Net charge per residue -- the length-normalised cationicity."""
    n = pep.length
    return float(net_charge(pep, pH, scale) / n) if n else float("nan")


def titration_curve(
    pep: Peptide,
    ph_grid: np.ndarray | None = None,
    scale: str = "thurlkill",
) -> tuple[np.ndarray, np.ndarray]:
    """(pH, Z) arrays over a grid; convenient for figures and features."""
    if ph_grid is None:
        ph_grid = np.linspace(2.0, 10.0, 161)
    return ph_grid, net_charge(pep, ph_grid, scale)


def charge_buffering(pep: Peptide, pH: float, scale: str = "thurlkill",
                     dpH: float = 1e-3) -> float:
    """-dZ/dpH: how sharply the peptide's charge responds to pH.

    Large values flag histidine-driven pH switching in the food-relevant
    window, which is the mechanistic signature this project is built to detect.
    """
    hi = net_charge(pep, pH + dpH, scale)
    lo = net_charge(pep, pH - dpH, scale)
    return float(-(hi - lo) / (2.0 * dpH))


def hydrophobic_moment(
    pep: Peptide,
    angle_deg: float = 100.0,
    window: int | None = None,
    scale: dict[str, float] | None = None,
) -> float:
    """Maximum Eisenberg hydrophobic moment <mu_H> over a sliding window.

    angle_deg=100 is the alpha-helix periodicity; use 180 for beta-sheet.
    Returns the window-maximum, normalised per residue, which is the standard
    amphipathicity descriptor for AMPs.
    """
    h = scale or EISENBERG
    seq = pep.sequence
    if not seq:
        return float("nan")
    w = window or min(18, len(seq))
    w = max(2, min(w, len(seq)))
    delta = np.deg2rad(angle_deg)

    best = 0.0
    for start in range(0, len(seq) - w + 1):
        sub = seq[start:start + w]
        vals = np.array([h.get(a, 0.0) for a in sub])
        angles = delta * np.arange(len(sub))
        mu = np.hypot((vals * np.cos(angles)).sum(), (vals * np.sin(angles)).sum())
        best = max(best, mu / len(sub))
    return float(best)


def gravy(pep: Peptide) -> float:
    """Grand average of hydropathy (Kyte-Doolittle)."""
    seq = pep.sequence
    if not seq:
        return float("nan")
    return float(np.mean([KYTE_DOOLITTLE.get(a, 0.0) for a in seq]))


def interfacial_hydrophobicity(pep: Peptide) -> float:
    """Summed Wimley-White interfacial transfer free energy (kcal/mol).

    Negative values indicate favourable partitioning into the membrane
    interface, which is the first step of the accepted AMP mechanism.
    """
    seq = pep.sequence
    if not seq:
        return float("nan")
    return float(sum(WIMLEY_WHITE_INTERFACE.get(a, 0.0) for a in seq))


def hydrophobic_fraction(pep: Peptide) -> float:
    """Fraction of residues that are strongly hydrophobic (KD > 1.5)."""
    seq = pep.sequence
    if not seq:
        return float("nan")
    return float(sum(KYTE_DOOLITTLE.get(a, 0.0) > 1.5 for a in seq) / len(seq))


# ---------------------------------------------------------------------------
# Interfacial pH shift (Gouy-Chapman)
# ---------------------------------------------------------------------------

def interfacial_pH(
    bulk_pH: float,
    surface_potential_mV: float = -60.0,
    temperature_K: float = 298.15,
) -> float:
    """Local pH at a charged membrane surface.

    An anionic bacterial membrane concentrates protons at its surface, so the
    pH a peptide experiences on approach is lower than bulk:

        pH_surface = pH_bulk + e*psi_0 / (2.303 kT)

    With psi_0 ~= -60 mV (typical for a PG-rich Gram-positive surface) the
    shift is about -1 pH unit. That is large enough to change both the
    peptide's protonation state and the local undissociated-acid fraction,
    and it is a term no existing food model carries.
    """
    f_rt = 96485.33212 / (8.314462618 * temperature_K)  # 1/V
    return float(bulk_pH + (surface_potential_mV * 1e-3) * f_rt / np.log(10.0))


def surface_potential_from_charge(
    sigma_C_per_m2: float,
    ionic_strength_M: float,
    temperature_K: float = 298.15,
) -> float:
    """Gouy-Chapman surface potential (mV) from surface charge density.

    sigma = sqrt(8 eps eps0 kT c) * sinh(e psi / 2kT)

    Screening by ionic strength flattens the potential, which is one route by
    which added salt antagonises cationic AMPs -- the salt-sensitivity effect
    reported throughout the AMP literature. Carrying it explicitly lets the
    model separate ionic screening from acid speciation.
    """
    eps0 = 8.8541878128e-12
    eps_r = 78.4
    kT = 1.380649e-23 * temperature_K
    e = 1.602176634e-19
    n_bulk = ionic_strength_M * 1000.0 * 6.02214076e23  # ions per m^3
    if n_bulk <= 0:
        return float("nan")
    pref = np.sqrt(8.0 * eps_r * eps0 * kT * n_bulk)
    x = np.clip(sigma_C_per_m2 / pref, -50, 50)
    psi = 2.0 * kT / e * np.arcsinh(x)
    return float(psi * 1000.0)
