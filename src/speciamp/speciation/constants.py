"""Thermodynamic constants for food-relevant organic acids.

All pKa values are thermodynamic (zero ionic strength, 25 degC) unless noted.
Sources are recorded per-acid in the ``source`` field so the provenance of every
number is auditable from the manuscript.

Conventions
-----------
``pka`` is an ordered list of successive dissociation constants, pKa1 < pKa2 < ...
For an acid with N dissociable protons the fully protonated form is H_N A with
charge ``z_fully_protonated`` (0 for neutral carboxylic acids).

``logp`` refers to the *undissociated* (fully protonated) neutral species, which
is the membrane-permeant form in weak-acid theory. ``dH`` is the standard
enthalpy of dissociation (kJ/mol) for the first proton, used for the van 't Hoff
temperature correction; None means no correction is applied.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Acid:
    """A weak acid with its dissociation ladder and physicochemical descriptors."""

    name: str
    formula: str
    pka: tuple[float, ...]
    mw: float  # g/mol of the fully protonated form
    logp: float | None = None  # octanol/water, undissociated species
    dH: tuple[float | None, ...] = ()  # kJ/mol per dissociation step
    z_fully_protonated: int = 0
    aliases: tuple[str, ...] = ()
    source: str = ""
    # Setschenow salting-out coefficient for the neutral species (L/mol).
    # Small positive values are typical for short-chain acids.
    setschenow: float = 0.0

    @property
    def n_protons(self) -> int:
        return len(self.pka)

    @property
    def charges(self) -> tuple[int, ...]:
        """Charge of each species, from fully protonated to fully deprotonated."""
        z0 = self.z_fully_protonated
        return tuple(z0 - i for i in range(self.n_protons + 1))

    def species_names(self) -> tuple[str, ...]:
        """Human-readable species labels, e.g. ('H2A', 'HA-', 'A2-')."""
        n = self.n_protons
        out = []
        for i in range(n + 1):
            n_h = n - i
            z = self.charges[i]
            h = "" if n_h == 0 else ("H" if n_h == 1 else f"H{n_h}")
            if z == 0:
                zs = ""
            elif abs(z) == 1:
                zs = "+" if z > 0 else "-"
            else:
                zs = f"{abs(z)}{'+' if z > 0 else '-'}"
            out.append(f"{h}A{zs}")
        return tuple(out)


# ---------------------------------------------------------------------------
# Food-relevant organic acids
# ---------------------------------------------------------------------------
# pKa values follow CRC Handbook of Chemistry and Physics (97th ed.) and
# Goldberg, Kishore & Lennen (2002) J. Phys. Chem. Ref. Data 31:231-370
# "Thermodynamic Quantities for the Ionization Reactions of Buffers".

ACIDS: dict[str, Acid] = {}


def _register(acid: Acid) -> None:
    ACIDS[acid.name] = acid
    for alias in acid.aliases:
        ACIDS[alias] = acid


_register(Acid(
    name="acetic", formula="C2H4O2", pka=(4.756,), mw=60.052, logp=-0.17,
    dH=(-0.41,), aliases=("acetate", "ethanoic"),
    source="CRC 97th ed.; Goldberg 2002", setschenow=0.07,
))
_register(Acid(
    name="lactic", formula="C3H6O3", pka=(3.860,), mw=90.078, logp=-0.72,
    dH=(-0.07,), aliases=("lactate", "2-hydroxypropanoic"),
    source="CRC 97th ed.", setschenow=0.03,
))
_register(Acid(
    name="propionic", formula="C3H6O2", pka=(4.874,), mw=74.079, logp=0.33,
    dH=(-0.67,), aliases=("propionate", "propanoic"),
    source="CRC 97th ed.; Goldberg 2002", setschenow=0.09,
))
_register(Acid(
    name="butyric", formula="C4H8O2", pka=(4.817,), mw=88.106, logp=0.79,
    dH=(-2.9,), aliases=("butyrate", "butanoic"),
    source="CRC 97th ed.", setschenow=0.11,
))
_register(Acid(
    name="formic", formula="CH2O2", pka=(3.745,), mw=46.025, logp=-0.54,
    dH=(-0.25,), aliases=("formate", "methanoic"),
    source="CRC 97th ed.", setschenow=0.05,
))
_register(Acid(
    name="citric", formula="C6H8O7", pka=(3.128, 4.761, 6.396), mw=192.123,
    logp=-1.72, dH=(4.07, 2.23, -3.38), aliases=("citrate",),
    source="CRC 97th ed.; Goldberg 2002", setschenow=0.0,
))
_register(Acid(
    name="malic", formula="C4H6O5", pka=(3.400, 5.200), mw=134.087, logp=-1.26,
    dH=(2.1, -1.3), aliases=("malate",),
    source="CRC 97th ed.", setschenow=0.0,
))
_register(Acid(
    name="tartaric", formula="C4H6O6", pka=(3.036, 4.366), mw=150.087, logp=-1.91,
    dH=(2.9, -1.0), aliases=("tartrate",),
    source="CRC 97th ed.", setschenow=0.0,
))
_register(Acid(
    name="succinic", formula="C4H6O4", pka=(4.207, 5.636), mw=118.088, logp=-0.59,
    dH=(3.0, -0.5), aliases=("succinate",),
    source="CRC 97th ed.; Goldberg 2002", setschenow=0.0,
))
_register(Acid(
    name="fumaric", formula="C4H4O4", pka=(3.030, 4.440), mw=116.072, logp=0.46,
    dH=(None, None), aliases=("fumarate",),
    source="CRC 97th ed.", setschenow=0.0,
))
_register(Acid(
    name="sorbic", formula="C6H8O2", pka=(4.760,), mw=112.128, logp=1.33,
    dH=(None,), aliases=("sorbate", "2,4-hexadienoic"),
    source="CRC 97th ed.", setschenow=0.15,
))
_register(Acid(
    name="benzoic", formula="C7H6O2", pka=(4.204,), mw=122.123, logp=1.87,
    dH=(0.4,), aliases=("benzoate",),
    source="CRC 97th ed.", setschenow=0.17,
))
_register(Acid(
    name="ascorbic", formula="C6H8O6", pka=(4.100, 11.600), mw=176.124, logp=-1.85,
    dH=(None, None), aliases=("ascorbate", "vitamin_c"),
    source="CRC 97th ed.", setschenow=0.0,
))
_register(Acid(
    name="gluconic", formula="C6H12O7", pka=(3.860,), mw=196.155, logp=-2.5,
    dH=(None,), aliases=("gluconate",),
    source="CRC 97th ed.", setschenow=0.0,
))
_register(Acid(
    name="adipic", formula="C6H10O4", pka=(4.430, 5.410), mw=146.141, logp=0.08,
    dH=(None, None), aliases=("adipate",),
    source="CRC 97th ed.", setschenow=0.0,
))
_register(Acid(
    name="phosphoric", formula="H3PO4", pka=(2.148, 7.198, 12.350), mw=97.995,
    logp=None, dH=(-8.0, 3.6, 16.0), aliases=("phosphate",),
    source="CRC 97th ed.; Goldberg 2002", setschenow=0.0,
))
_register(Acid(
    name="carbonic", formula="H2CO3", pka=(6.352, 10.329), mw=62.025, logp=None,
    dH=(9.15, 14.9), aliases=("carbonate", "bicarbonate"),
    source="CRC 97th ed.", setschenow=0.0,
))
_register(Acid(
    name="caprylic", formula="C8H16O2", pka=(4.890,), mw=144.212, logp=3.05,
    dH=(None,), aliases=("octanoic", "caprylate"),
    source="CRC 97th ed.", setschenow=0.2,
))
_register(Acid(
    name="levulinic", formula="C5H8O3", pka=(4.590,), mw=116.116, logp=-0.49,
    dH=(None,), aliases=("levulinate", "4-oxopentanoic"),
    source="CRC 97th ed.", setschenow=0.0,
))


# ---------------------------------------------------------------------------
# Counter-ions
# ---------------------------------------------------------------------------
# The Rutgers nisin/lactate work (Houtsma et al.; and the lactate-salt series)
# found that metal cations, not the lactate anion, drove synergy with nisin.
# We therefore carry explicit counter-ion identity, charge, and ionic radius so
# that cation effects are separable from pure speciation effects in the model.

@dataclass(frozen=True)
class Cation:
    name: str
    charge: int
    # Effective hydrated (Kielland) ion-size parameter, Angstrom, for extended
    # Debye-Huckel.
    a_kielland: float
    mw: float
    # Does this cation form appreciable complexes with carboxylates?
    complexing: bool = False
    aliases: tuple[str, ...] = ()


CATIONS: dict[str, Cation] = {}


def _register_cation(c: Cation) -> None:
    CATIONS[c.name] = c
    for alias in c.aliases:
        CATIONS[alias] = c


_register_cation(Cation("Na", 1, 4.0, 22.990, False, ("sodium", "na+")))
_register_cation(Cation("K", 1, 3.0, 39.098, False, ("potassium", "k+")))
_register_cation(Cation("NH4", 1, 2.5, 18.039, False, ("ammonium",)))
_register_cation(Cation("Ca", 2, 6.0, 40.078, True, ("calcium", "ca2+")))
_register_cation(Cation("Mg", 2, 8.0, 24.305, True, ("magnesium", "mg2+")))
_register_cation(Cation("Zn", 2, 6.0, 65.38, True, ("zinc", "zn2+")))
_register_cation(Cation("Al", 3, 9.0, 26.982, True, ("aluminium", "aluminum", "al3+")))
_register_cation(Cation("H", 1, 9.0, 1.008, False, ("proton", "h+")))

ANION_KIELLAND: dict[str, float] = {
    # Charge -> default Kielland size parameter for organic anions (Angstrom).
    # Carboxylates are large, weakly hydrated ions.
    "monocarboxylate": 3.5,
    "dicarboxylate": 5.0,
    "tricarboxylate": 5.0,
    "chloride": 3.0,
    "hydroxide": 3.5,
}

# Stability constants log K for 1:1 metal-carboxylate complexes at I=0.
# Used to correct free-anion activity in the presence of divalent cations.
# Source: NIST Critically Selected Stability Constants (SRD 46), 25 degC.
COMPLEX_LOGK: dict[tuple[str, str], float] = {
    ("Ca", "lactic"): 0.90,
    ("Ca", "acetic"): 0.53,
    ("Ca", "citric"): 3.50,
    ("Ca", "malic"): 1.95,
    ("Ca", "tartaric"): 1.80,
    ("Ca", "succinic"): 1.20,
    ("Mg", "lactic"): 0.93,
    ("Mg", "acetic"): 0.51,
    ("Mg", "citric"): 3.37,
    ("Mg", "malic"): 1.70,
    ("Mg", "tartaric"): 1.36,
    ("Mg", "succinic"): 1.20,
    ("Zn", "lactic"): 1.86,
    ("Zn", "acetic"): 1.03,
    ("Zn", "citric"): 4.98,
    ("Zn", "malic"): 2.93,
}

# Water autoprotolysis, 25 degC, I=0
PKW_25C = 13.997
# Debye-Huckel A parameter (mol/L)^-0.5 at 25 degC in water
DH_A_25C = 0.5092
# Debye-Huckel B parameter (Angstrom^-1 (mol/L)^-0.5) at 25 degC
DH_B_25C = 0.3283
R_GAS = 8.314462618e-3  # kJ/(mol K)
T_REF = 298.15  # K


def get_acid(name: str) -> Acid:
    """Look up an acid by name or alias, case-insensitively."""
    key = name.strip().lower().replace(" ", "_").replace("-", "_")
    if key in ACIDS:
        return ACIDS[key]
    raise KeyError(
        f"Unknown acid {name!r}. Known: {sorted(set(a.name for a in ACIDS.values()))}"
    )


def get_cation(name: str) -> Cation:
    """Look up a cation by name or alias, case-insensitively."""
    key = name.strip().lower()
    for k, v in CATIONS.items():
        if k.lower() == key:
            return v
    raise KeyError(
        f"Unknown cation {name!r}. Known: {sorted(set(c.name for c in CATIONS.values()))}"
    )


def list_acids() -> list[str]:
    """Canonical names of all registered acids."""
    return sorted({a.name for a in ACIDS.values()})
