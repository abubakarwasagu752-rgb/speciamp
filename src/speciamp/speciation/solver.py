"""Self-consistent multi-acid speciation solver.

Core object is :class:`Solution` -- a description of an aqueous system (one or
more weak acids, their salts, background electrolyte, temperature) that can be
speciated either at a *prescribed* pH or at its *free* (charge-balance) pH.

The solver is deliberately explicit about three things that published food
models gloss over:

1. **Ionic strength is solved self-consistently.** Conditional pKa values
   depend on I, and I depends on the speciation those pKa values produce. We
   iterate to a fixed point rather than using thermodynamic pKa at face value.

2. **Counter-ions are first-class.** A lactate buffer made with NaOH, KOH or
   Ca(OH)2 has identical speciation of the lactate ladder but different ionic
   strength, different free-anion activity (via complexation) and -- per the
   lactate-salt series in the nisin literature -- different antimicrobial
   behaviour. The solver reports cation identity and free/complexed anion
   pools so downstream models can separate those effects.

3. **The electroneutrality slack is accounted for.** Holding a solution at a
   prescribed pH requires titrant; those spectator ions contribute to I and
   are not silently discarded.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import brentq

from . import activity as act
from .constants import (
    ANION_KIELLAND,
    COMPLEX_LOGK,
    Acid,
    Cation,
    get_acid,
    get_cation,
)

MAX_ITER = 200
TOL = 1e-12


# ---------------------------------------------------------------------------
# Input description
# ---------------------------------------------------------------------------

@dataclass
class AcidComponent:
    """One acid present in solution, as free acid plus its salt.

    Parameters
    ----------
    acid
        Acid name (resolved through the constants registry) or an ``Acid``.
    c_acid
        Molar concentration added as the free (protonated) acid, mol/L.
    c_salt
        Molar concentration added as the salt, mol/L, expressed as moles of
        the *acid residue* (so 0.1 M sodium lactate -> ``c_salt=0.1``).
    cation
        Counter-ion of the salt. Ignored when ``c_salt`` is 0.
    salt_protons_removed
        How many protons the salt form has lost. 1 for sodium lactate or
        monosodium citrate, 3 for trisodium citrate. Defaults to full
        deprotonation of a monoprotic acid and to 1 for polyprotic acids
        unless given explicitly.
    """

    acid: Acid | str
    c_acid: float = 0.0
    c_salt: float = 0.0
    cation: Cation | str = "Na"
    salt_protons_removed: int | None = None

    def __post_init__(self) -> None:
        if isinstance(self.acid, str):
            self.acid = get_acid(self.acid)
        if isinstance(self.cation, str):
            self.cation = get_cation(self.cation)
        if self.salt_protons_removed is None:
            self.salt_protons_removed = 1
        if not (1 <= self.salt_protons_removed <= self.acid.n_protons):
            raise ValueError(
                f"salt_protons_removed must be in [1, {self.acid.n_protons}] "
                f"for {self.acid.name}, got {self.salt_protons_removed}"
            )
        if self.c_acid < 0 or self.c_salt < 0:
            raise ValueError("concentrations must be non-negative")

    @property
    def c_total(self) -> float:
        """Total analytical concentration of the acid residue, mol/L."""
        return self.c_acid + self.c_salt

    @property
    def kielland(self) -> float:
        n = self.acid.n_protons
        return ANION_KIELLAND[
            {1: "monocarboxylate", 2: "dicarboxylate"}.get(n, "tricarboxylate")
        ]


@dataclass
class Solution:
    """An aqueous system to be speciated."""

    components: list[AcidComponent] = field(default_factory=list)
    # Background strong electrolyte, e.g. NaCl in a microbiological medium.
    background_salt_M: float = 0.0
    background_cation: Cation | str = "Na"
    background_cation_charge: int | None = None
    temperature_K: float = 298.15
    activity_model: str = "davies"
    # Enable 1:1 metal-carboxylate complexation where constants are known.
    complexation: bool = True

    def __post_init__(self) -> None:
        if isinstance(self.background_cation, str):
            self.background_cation = get_cation(self.background_cation)
        for i, c in enumerate(self.components):
            if not isinstance(c, AcidComponent):
                raise TypeError(f"components[{i}] must be an AcidComponent")

    @classmethod
    def simple(
        cls,
        acid: str,
        c_total_M: float,
        *,
        fraction_as_salt: float = 0.0,
        cation: str = "Na",
        nacl_M: float = 0.0,
        temperature_K: float = 298.15,
        activity_model: str = "davies",
    ) -> Solution:
        """Convenience constructor for the common single-acid case."""
        if not 0.0 <= fraction_as_salt <= 1.0:
            raise ValueError("fraction_as_salt must be in [0, 1]")
        return cls(
            components=[
                AcidComponent(
                    acid=acid,
                    c_acid=c_total_M * (1.0 - fraction_as_salt),
                    c_salt=c_total_M * fraction_as_salt,
                    cation=cation,
                )
            ],
            background_salt_M=nacl_M,
            temperature_K=temperature_K,
            activity_model=activity_model,
        )


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------

@dataclass
class SpeciationResult:
    """Full speciation of a :class:`Solution` at one pH."""

    pH: float
    ionic_strength: float
    temperature_K: float
    activity_model: str
    # Per-acid-name -> array of species concentrations, protonated -> deprotonated
    species: dict[str, np.ndarray]
    fractions: dict[str, np.ndarray]
    conditional_pka: dict[str, np.ndarray]
    # Free (uncomplexed) concentration of the fully deprotonated anion
    free_anion: dict[str, float]
    complexed: dict[str, float]
    h_plus: float
    oh_minus: float
    # Spectator charge required for electroneutrality (positive = base added)
    titrant_charge: float
    converged: bool
    n_iter: int

    def undissociated(self, acid_name: str) -> float:
        """Concentration of the fully protonated (neutral, permeant) form, M."""
        return float(self.species[acid_name][0])

    def undissociated_fraction(self, acid_name: str) -> float:
        """Mole fraction present as the fully protonated form."""
        return float(self.fractions[acid_name][0])

    def total_anionic_charge(self, acid_name: str) -> float:
        """Sum of |z|*[species] over charged species of one acid, eq/L."""
        from .constants import get_acid as _ga
        charges = np.array(_ga(acid_name).charges, dtype=float)
        return float(np.sum(np.abs(charges) * self.species[acid_name] * (charges < 0)))

    def as_dict(self, acid_name: str) -> dict[str, float]:
        """Flat feature dictionary for one acid, ready for a DataFrame row."""
        from .constants import get_acid as _ga
        a = _ga(acid_name)
        names = a.species_names()
        out = {
            "pH": self.pH,
            "ionic_strength_M": self.ionic_strength,
            "temperature_K": self.temperature_K,
            "undissociated_M": self.undissociated(acid_name),
            "undissociated_frac": self.undissociated_fraction(acid_name),
            "free_anion_M": self.free_anion.get(acid_name, np.nan),
            "complexed_anion_M": self.complexed.get(acid_name, 0.0),
            "anionic_charge_eqL": self.total_anionic_charge(acid_name),
            "titrant_charge_eqL": self.titrant_charge,
        }
        for nm, c, f in zip(names, self.species[acid_name],
                            self.fractions[acid_name], strict=True):
            out[f"c_{nm}_M"] = float(c)
            out[f"frac_{nm}"] = float(f)
        for i, pk in enumerate(self.conditional_pka[acid_name], start=1):
            out[f"pKa{i}_cond"] = float(pk)
        return out


# ---------------------------------------------------------------------------
# Core maths
# ---------------------------------------------------------------------------

def _species_fractions(h: float, pkas: np.ndarray) -> np.ndarray:
    """Mole fractions of each protonation state, protonated -> deprotonated.

    Uses cumulative constants in log space for numerical stability at the
    extreme pH values that appear in acid-adapted food systems.

    alpha_n = beta_n [H]^(N-n) / sum_j beta_j [H]^(N-j),  beta_n = prod_{i<=n} Ka_i
    """
    n = len(pkas)
    log_h = np.log10(h)
    # log10(beta_j [H]^(N-j)) = -sum_{i<=j} pKa_i + (N-j) log10[H]
    cum_pka = np.concatenate(([0.0], np.cumsum(pkas)))
    exps = -cum_pka + (n - np.arange(n + 1)) * log_h
    exps -= exps.max()  # stabilise
    terms = np.power(10.0, exps)
    return terms / terms.sum()


def _ionic_strength(
    sol: Solution,
    species: dict[str, np.ndarray],
    h: float,
    oh: float,
) -> tuple[float, float]:
    """Ionic strength (mol/L) and the titrant charge needed for electroneutrality.

    Every charged solute contributes 0.5*c*z^2. The titrant is modelled as a
    monovalent spectator pair (Na+ / Cl-), which is what NaOH/HCl adjustment
    actually adds.
    """
    i_sum = 0.5 * (h * 1.0 + oh * 1.0)
    charge_sum = h - oh

    for comp in sol.components:
        a = comp.acid
        charges = np.asarray(a.charges, dtype=float)
        c = species[a.name]
        i_sum += 0.5 * float(np.sum(c * charges**2))
        charge_sum += float(np.sum(c * charges))
        # Counter-ion introduced with the salt
        if comp.c_salt > 0:
            z = comp.cation.charge
            n_cat = comp.c_salt * comp.salt_protons_removed / z
            i_sum += 0.5 * n_cat * z**2
            charge_sum += n_cat * z

    if sol.background_salt_M > 0:
        z = (
            sol.background_cation_charge
            if sol.background_cation_charge is not None
            else sol.background_cation.charge
        )
        n_cat = sol.background_salt_M / z
        i_sum += 0.5 * (n_cat * z**2 + sol.background_salt_M * 1.0)
        # background salt is charge-neutral overall; no charge_sum contribution

    # Titrant required to close the balance
    titrant = -charge_sum
    i_sum += 0.5 * abs(titrant)
    return float(i_sum), float(titrant)


def _complexation(
    sol: Solution,
    species: dict[str, np.ndarray],
    ionic_strength: float,
) -> tuple[dict[str, float], dict[str, float]]:
    """1:1 metal-carboxylate complexation of the fully deprotonated anion.

    Solves the quadratic for  M + A <-> MA  with conditional stability constant
    K' = K * gamma_M gamma_A / gamma_MA. Returns free and complexed anion pools.
    When no divalent cation is present (or complexation is disabled) the free
    anion equals the total deprotonated anion.
    """
    free: dict[str, float] = {}
    bound: dict[str, float] = {}

    for comp in sol.components:
        a = comp.acid
        a_tot = float(species[a.name][-1])  # fully deprotonated
        free[a.name] = a_tot
        bound[a.name] = 0.0
        if not sol.complexation or comp.c_salt <= 0:
            continue
        cat = comp.cation
        if not cat.complexing:
            continue
        logk = COMPLEX_LOGK.get((cat.name, a.name))
        if logk is None:
            continue

        z_a = abs(a.charges[-1])
        # Conditional constant
        lg_m = act.log_gamma(cat.charge, ionic_strength, sol.activity_model,
                             cat.a_kielland, sol.temperature_K)
        lg_a = act.log_gamma(-z_a, ionic_strength, sol.activity_model,
                             comp.kielland, sol.temperature_K)
        z_ma = cat.charge - z_a
        lg_ma = (
            act.log_gamma(z_ma, ionic_strength, sol.activity_model,
                          comp.kielland, sol.temperature_K)
            if z_ma != 0 else 0.0
        )
        k_cond = 10.0 ** (logk + lg_m + lg_a - lg_ma)

        m_tot = comp.c_salt * comp.salt_protons_removed / cat.charge
        if m_tot <= 0 or a_tot <= 0:
            continue
        # K = x / ((M-x)(A-x))  ->  K x^2 - (1 + K(M+A)) x + K M A = 0
        b = 1.0 + k_cond * (m_tot + a_tot)
        disc = b * b - 4.0 * k_cond * k_cond * m_tot * a_tot
        disc = max(disc, 0.0)
        x = (b - np.sqrt(disc)) / (2.0 * k_cond)
        x = float(np.clip(x, 0.0, min(m_tot, a_tot)))
        free[a.name] = a_tot - x
        bound[a.name] = x

    return free, bound


def speciate_at_pH(sol: Solution, pH: float) -> SpeciationResult:
    """Speciate a solution at a prescribed pH, solving I self-consistently."""
    h_act = 10.0 ** (-pH)  # pH is defined on activity
    ionic_strength = 0.0
    converged = False
    n_iter = 0

    species: dict[str, np.ndarray] = {}
    fractions: dict[str, np.ndarray] = {}
    cond_pka: dict[str, np.ndarray] = {}
    h_conc = h_act
    oh_conc = 0.0
    titrant = 0.0

    for iteration in range(1, MAX_ITER + 1):
        n_iter = iteration
        # Convert pH (activity) to free proton concentration
        lg_h = act.log_gamma(1, ionic_strength, sol.activity_model, 9.0,
                             sol.temperature_K)
        h_conc = h_act / (10.0**lg_h)
        pkw_val = act.pkw(sol.temperature_K, ionic_strength, sol.activity_model)
        oh_conc = 10.0 ** (-pkw_val) / h_conc

        for comp in sol.components:
            a = comp.acid
            pkas = []
            for step in range(a.n_protons):
                pk = a.pka[step]
                dH = a.dH[step] if step < len(a.dH) else None
                pk = act.vant_hoff_pka(pk, dH, sol.temperature_K)
                pk = act.conditional_pka(
                    pk,
                    z_protonated=a.charges[step],
                    ionic_strength=ionic_strength,
                    model=sol.activity_model,
                    a_kielland=comp.kielland,
                    temperature_K=sol.temperature_K,
                    setschenow=a.setschenow,
                )
                pkas.append(pk)
            pkas_arr = np.asarray(pkas, dtype=float)
            frac = _species_fractions(h_conc, pkas_arr)
            species[a.name] = frac * comp.c_total
            fractions[a.name] = frac
            cond_pka[a.name] = pkas_arr

        new_I, titrant = _ionic_strength(sol, species, h_conc, oh_conc)
        if abs(new_I - ionic_strength) < 1e-10:
            ionic_strength = new_I
            converged = True
            break
        # Damped update keeps the fixed-point iteration stable for strong acids
        ionic_strength = 0.5 * ionic_strength + 0.5 * new_I

    free, bound = _complexation(sol, species, ionic_strength)

    return SpeciationResult(
        pH=pH,
        ionic_strength=ionic_strength,
        temperature_K=sol.temperature_K,
        activity_model=sol.activity_model,
        species=species,
        fractions=fractions,
        conditional_pka=cond_pka,
        free_anion=free,
        complexed=bound,
        h_plus=h_conc,
        oh_minus=oh_conc,
        titrant_charge=titrant,
        converged=converged,
        n_iter=n_iter,
    )


def _charge_balance(sol: Solution, pH: float) -> float:
    """Net charge of the solution at a given pH, with no titrant allowed.

    Root of this function is the free (unadjusted) pH of the mixture.
    """
    res = speciate_at_pH(sol, pH)
    net = res.h_plus - res.oh_minus
    for comp in sol.components:
        a = comp.acid
        charges = np.asarray(a.charges, dtype=float)
        net += float(np.sum(res.species[a.name] * charges))
        if comp.c_salt > 0:
            z = comp.cation.charge
            net += comp.c_salt * comp.salt_protons_removed / z * z
    return net


def free_pH(sol: Solution, bracket: tuple[float, float] = (0.5, 13.5)) -> float:
    """pH the mixture reaches on its own, from electroneutrality.

    This is what you get when you dissolve the acid and its salt in water and
    do not adjust. Comparing it against the assay pH reported in a data source
    is a useful consistency check on that record.
    """
    lo, hi = bracket
    f_lo, f_hi = _charge_balance(sol, lo), _charge_balance(sol, hi)
    if f_lo * f_hi > 0:
        raise ValueError(
            f"charge balance does not bracket a root on [{lo}, {hi}] "
            f"(f={f_lo:.3e}, {f_hi:.3e}); check concentrations"
        )
    return float(brentq(lambda p: _charge_balance(sol, p), lo, hi, xtol=1e-8))


def buffer_capacity(sol: Solution, pH: float, dpH: float = 1e-3) -> float:
    """Van Slyke buffer capacity beta = dC_base/dpH, mol/L per pH unit.

    Computed numerically from the titrant charge required to hold the system at
    pH +/- dpH. Food matrices with high buffer capacity resist the pH drop that
    drives weak-acid inhibition, so beta is a genuinely predictive covariate
    rather than a diagnostic.
    """
    hi = speciate_at_pH(sol, pH + dpH).titrant_charge
    lo = speciate_at_pH(sol, pH - dpH).titrant_charge
    return float((hi - lo) / (2.0 * dpH))


def undissociated_concentration(
    acid: str,
    c_total_M: float,
    pH: float,
    *,
    temperature_K: float = 298.15,
    nacl_M: float = 0.0,
    activity_model: str = "davies",
) -> float:
    """Shortcut: concentration of the permeant neutral acid form, mol/L.

    This is the single number that classical weak-acid-theory models use as the
    inhibitory driver. Exposed directly so that the ablation in the manuscript
    (``activity_model="none"`` vs ``"davies"``) is a one-argument change.
    """
    sol = Solution.simple(
        acid, c_total_M, nacl_M=nacl_M,
        temperature_K=temperature_K, activity_model=activity_model,
    )
    return speciate_at_pH(sol, pH).undissociated(get_acid(acid).name)
