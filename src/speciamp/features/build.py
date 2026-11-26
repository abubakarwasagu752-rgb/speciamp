"""Feature construction: the join between acid speciation and peptide state.

Design principle
----------------
Every feature is either (a) a quantity an experimentalist could measure, or
(b) an explicitly stated mechanistic hypothesis. Nothing is included because
"more features might help". That discipline is what lets the ablation in the
manuscript say something causal rather than merely predictive: when a
speciation block improves held-out error, we know which mechanism earned it.

Feature blocks
--------------
``peptide``      pH-independent sequence descriptors (length, hydrophobicity,
                 amphipathicity, composition).
``peptide_ph``   pH-dependent peptide state (net charge, charge density,
                 charge buffering). Requires assay pH.
``speciation``   Acid speciation at assay pH (undissociated acid, free anion,
                 conditional pKa, ionic strength, buffer capacity).
``interaction``  Cross terms encoding the mechanistic hypotheses below.
``environment``  Assay context (temperature, added salt, target organism).

The ablation compares nested subsets of these blocks, so the block structure is
part of the experimental design and is exposed via :data:`FEATURE_BLOCKS`.

Mechanistic hypotheses encoded in the interaction block
-------------------------------------------------------
H1 *Ion pairing*: a cationic peptide and an anionic carboxylate form ion pairs
   that reduce the peptide's effective charge and therefore its membrane
   affinity. Encoded as ``charge_x_free_anion``. Predicts antagonism rising
   with both peptide charge and free anion concentration, which is why the free
   (uncomplexed) anion is used rather than the total.

H2 *Permeant-acid co-action*: the undissociated acid crosses the membrane and
   acidifies the cytoplasm, while the peptide permeabilises it. The two
   mechanisms reinforce each other. Encoded as ``undissoc_x_charge`` and
   ``undissoc_x_hydrophobic``.

H3 *Interfacial proton enrichment*: the anionic bacterial surface lowers local
   pH relative to bulk, so both the peptide charge and the undissociated
   fraction at the membrane differ from their bulk values. Encoded as the
   ``_surface`` variants, computed at the Gouy-Chapman-shifted pH.

H4 *Electrostatic screening*: ionic strength screens the peptide-membrane
   attraction, antagonising cationic peptides independently of any acid
   effect. Encoded as ``charge_over_sqrt_I`` (Debye-length scaling).

H5 *Counter-ion specificity*: divalent cations compete with cationic peptides
   for anionic membrane sites and sequester carboxylates. Encoded via
   ``cation_charge`` and ``divalent_cation_M``. This is the term that lets the
   model represent the lactate-salt observations in the nisin literature,
   where the cation rather than the anion drove the effect.
"""

from __future__ import annotations

import logging
import warnings
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from ..peptide import ionization as ion
from ..peptide.library import PEPTIDES, unverified
from ..speciation import constants as sconst
from ..speciation import solver as ssolve

logger = logging.getLogger(__name__)


FEATURE_BLOCKS: dict[str, tuple[str, ...]] = {
    "peptide": (
        "pep_length", "pep_gravy", "pep_hydrophobic_moment",
        "pep_hydrophobic_fraction", "pep_interfacial_dG", "pep_mw",
        "pep_n_his", "pep_n_lys", "pep_n_arg", "pep_n_acidic",
        "pep_isoelectric_point",
    ),
    "peptide_ph": (
        "pep_charge", "pep_charge_density", "pep_charge_buffering",
        "pep_charge_surface", "pep_frac_max_charge",
    ),
    "speciation": (
        "acid_total_M", "acid_undissoc_M", "acid_undissoc_frac",
        "acid_free_anion_M", "acid_complexed_M", "acid_anionic_charge",
        "acid_pka1_cond", "acid_pka1_shift", "ionic_strength_M",
        "buffer_capacity", "acid_logp", "acid_n_protons",
        "acid_undissoc_M_surface", "pH_minus_pka1",
    ),
    "interaction": (
        "charge_x_free_anion", "undissoc_x_charge", "undissoc_x_hydrophobic",
        "charge_over_sqrt_I", "undissoc_logp_product",
        "charge_x_free_anion_surface", "permeant_flux_proxy",
    ),
    "environment": (
        "pH", "pH_surface", "temperature_K", "nacl_M",
        "cation_charge", "divalent_cation_M",
        "target_gram_positive", "target_gram_negative", "target_fungus",
    ),
}

ALL_FEATURES: tuple[str, ...] = tuple(
    f for block in FEATURE_BLOCKS.values() for f in block
)

# ---------------------------------------------------------------------------
# Ablation design
# ---------------------------------------------------------------------------
# The headline claim is that activity-corrected speciation beats the
# Henderson-Hasselbalch treatment used in the existing literature. For that
# comparison to mean anything, the two feature sets must differ ONLY in that
# respect.
#
# An earlier version of this design failed that requirement: its
# "full_speciation" set also added the peptide-charge and environment blocks,
# so the comparison silently bundled three changes together. A null control --
# a synthetic target with no acid dependence whatsoever -- still showed a ~30%
# "improvement from speciation", because the extra blocks carried real signal.
#
# The fix is the matched pair below. ``acid_naive`` and ``acid_corrected`` have
# the SAME number of features in the SAME roles on the SAME common base; the
# only difference is whether the undissociated-acid quantities were computed
# with thermodynamic pKa (the literature treatment) or with conditional pKa at
# the solution's own ionic strength. Any difference between those two rows is
# attributable to the chemistry and nothing else.

#: Common base shared by both arms of the matched comparison.
_COMMON_BASE: tuple[str, ...] = (
    FEATURE_BLOCKS["peptide"] + FEATURE_BLOCKS["peptide_ph"]
    + FEATURE_BLOCKS["environment"]
)

#: Three acid descriptors computed the way the existing literature computes
#: them: Henderson-Hasselbalch with thermodynamic pKa, no activity correction.
ACID_NAIVE: tuple[str, ...] = (
    "acid_total_M", "acid_undissoc_M_ideal", "acid_undissoc_frac_ideal",
)

#: The same three descriptors, activity-corrected. Matched one-for-one.
ACID_CORRECTED: tuple[str, ...] = (
    "acid_total_M", "acid_undissoc_M", "acid_undissoc_frac",
)

ABLATION_SETS: dict[str, tuple[str, ...]] = {
    # --- context rows: how much does each kind of information add at all? ---
    "peptide_only": FEATURE_BLOCKS["peptide"],
    "peptide_plus_pH": FEATURE_BLOCKS["peptide"] + ("pH",),
    "peptide_charge_no_acid": _COMMON_BASE,

    # --- the matched comparison: identical except for the chemistry ---
    "acid_naive": _COMMON_BASE + ACID_NAIVE,
    "acid_corrected": _COMMON_BASE + ACID_CORRECTED,

    # --- what the richer speciation description buys beyond those three ---
    "full_speciation": (
        FEATURE_BLOCKS["peptide"] + FEATURE_BLOCKS["peptide_ph"]
        + FEATURE_BLOCKS["speciation"] + FEATURE_BLOCKS["environment"]
    ),
    "full_speciation_plus_interaction": ALL_FEATURES,
}

#: Comparisons the interpretation layer should make, as
#: ``(title, baseline_set, improved_set, what_it_tests)``. Declared here so the
#: experimental design lives beside the feature definitions rather than being
#: hard-coded in the reporting code.
ABLATION_COMPARISONS: tuple[tuple[str, str, str, str], ...] = (
    (
        "Effect of activity-corrected thermodynamics",
        "acid_naive", "acid_corrected",
        "MATCHED comparison: same feature count, same base, differing only in "
        "whether conditional pKa replaced thermodynamic pKa. This is the "
        "paper's central methodological claim.",
    ),
    (
        "Effect of the richer speciation description",
        "acid_corrected", "full_speciation",
        "Adds free anion, complexation, buffer capacity and interfacial terms. "
        "Not feature-count matched, so read it as an upper bound.",
    ),
    (
        "Effect of mechanistic interaction terms",
        "full_speciation", "full_speciation_plus_interaction",
        "Tests hypotheses H1-H5.",
    ),
    (
        "Effect of any acid information at all",
        "peptide_charge_no_acid", "full_speciation_plus_interaction",
        "Sanity check. If this is null, no acid feature matters and the rows "
        "above cannot be meaningful either.",
    ),
)


@dataclass
class Condition:
    """One experimental condition to featurise."""

    peptide: str
    pH: float
    acid: str | None = None
    acid_total_M: float = 0.0
    fraction_as_salt: float = 0.0
    cation: str = "Na"
    nacl_M: float = 0.0
    temperature_K: float = 298.15
    target_group: str = "unknown"
    surface_potential_mV: float = -60.0
    activity_model: str = "davies"
    extra: dict[str, Any] | None = None


def _peptide_features(pep: ion.Peptide) -> dict[str, float]:
    """pH-independent sequence descriptors."""
    seq = pep.sequence
    acidic = seq.count("D") + seq.count("E") if seq else 0
    return {
        "pep_length": float(pep.length),
        "pep_gravy": ion.gravy(pep),
        "pep_hydrophobic_moment": ion.hydrophobic_moment(pep),
        "pep_hydrophobic_fraction": ion.hydrophobic_fraction(pep),
        "pep_interfacial_dG": ion.interfacial_hydrophobicity(pep),
        "pep_mw": pep.molecular_weight(),
        "pep_n_his": float(seq.count("H")) if seq else 0.0,
        "pep_n_lys": float(seq.count("K")) if seq else 0.0,
        "pep_n_arg": float(seq.count("R")) if seq else 0.0,
        "pep_n_acidic": float(acidic),
        "pep_isoelectric_point": ion.isoelectric_point(pep),
    }


def _peptide_ph_features(
    pep: ion.Peptide, pH: float, pH_surface: float, scale: str
) -> dict[str, float]:
    """pH-dependent peptide state, in bulk and at the membrane interface."""
    z = ion.net_charge(pep, pH, scale)
    z_surf = ion.net_charge(pep, pH_surface, scale)
    z_max = ion.net_charge(pep, 1.0, scale)  # fully protonated limit
    return {
        "pep_charge": float(z),
        "pep_charge_density": float(z / pep.length) if pep.length else np.nan,
        "pep_charge_buffering": ion.charge_buffering(pep, pH, scale),
        "pep_charge_surface": float(z_surf),
        "pep_frac_max_charge": float(z / z_max) if z_max else np.nan,
    }


def _speciation_features(cond: Condition, pH_surface: float) -> dict[str, float]:
    """Acid speciation at bulk and interfacial pH, plus the ideal-model
    counterparts used by the naive-Henderson-Hasselbalch ablation row."""
    if not cond.acid or cond.acid_total_M <= 0:
        # No acid present: emit explicit zeros, never NaN, so that
        # peptide-only rows remain usable by tree models.
        return {
            "acid_total_M": 0.0, "acid_undissoc_M": 0.0,
            "acid_undissoc_frac": 0.0, "acid_free_anion_M": 0.0,
            "acid_complexed_M": 0.0, "acid_anionic_charge": 0.0,
            "acid_pka1_cond": np.nan, "acid_pka1_shift": 0.0,
            "ionic_strength_M": cond.nacl_M, "buffer_capacity": 0.0,
            "acid_logp": np.nan, "acid_n_protons": 0.0,
            "acid_undissoc_M_surface": 0.0, "pH_minus_pka1": np.nan,
            "acid_undissoc_frac_ideal": 0.0, "acid_undissoc_M_ideal": 0.0,
        }

    acid = sconst.get_acid(cond.acid)
    sol = ssolve.Solution(
        components=[ssolve.AcidComponent(
            acid=acid,
            c_acid=cond.acid_total_M * (1.0 - cond.fraction_as_salt),
            c_salt=cond.acid_total_M * cond.fraction_as_salt,
            cation=cond.cation,
        )],
        background_salt_M=cond.nacl_M,
        temperature_K=cond.temperature_K,
        activity_model=cond.activity_model,
    )
    res = ssolve.speciate_at_pH(sol, cond.pH)
    res_surf = ssolve.speciate_at_pH(sol, pH_surface)

    # Ideal (thermodynamic-pKa, no activity correction) counterpart: this is
    # what the existing literature models compute.
    ideal_sol = ssolve.Solution(
        components=[ssolve.AcidComponent(
            acid=acid,
            c_acid=cond.acid_total_M * (1.0 - cond.fraction_as_salt),
            c_salt=cond.acid_total_M * cond.fraction_as_salt,
            cation=cond.cation,
        )],
        background_salt_M=cond.nacl_M,
        temperature_K=cond.temperature_K,
        activity_model="none",
    )
    ideal = ssolve.speciate_at_pH(ideal_sol, cond.pH)

    pka1_cond = float(res.conditional_pka[acid.name][0])
    try:
        beta = ssolve.buffer_capacity(sol, cond.pH)
    except Exception:  # noqa: BLE001
        beta = np.nan

    return {
        "acid_total_M": cond.acid_total_M,
        "acid_undissoc_M": res.undissociated(acid.name),
        "acid_undissoc_frac": res.undissociated_fraction(acid.name),
        "acid_free_anion_M": res.free_anion.get(acid.name, np.nan),
        "acid_complexed_M": res.complexed.get(acid.name, 0.0),
        "acid_anionic_charge": res.total_anionic_charge(acid.name),
        "acid_pka1_cond": pka1_cond,
        "acid_pka1_shift": pka1_cond - acid.pka[0],
        "ionic_strength_M": res.ionic_strength,
        "buffer_capacity": beta,
        "acid_logp": acid.logp if acid.logp is not None else np.nan,
        "acid_n_protons": float(acid.n_protons),
        "acid_undissoc_M_surface": res_surf.undissociated(acid.name),
        "pH_minus_pka1": cond.pH - pka1_cond,
        "acid_undissoc_frac_ideal": ideal.undissociated_fraction(acid.name),
        "acid_undissoc_M_ideal": ideal.undissociated(acid.name),
    }


def _interaction_features(pep_f: dict, spec_f: dict) -> dict[str, float]:
    """Cross terms encoding hypotheses H1-H5 (see the module docstring)."""
    z = pep_f.get("pep_charge", np.nan)
    z_surf = pep_f.get("pep_charge_surface", np.nan)
    free_anion = spec_f.get("acid_free_anion_M", 0.0)
    undissoc = spec_f.get("acid_undissoc_M", 0.0)
    undissoc_surf = spec_f.get("acid_undissoc_M_surface", 0.0)
    hydro = pep_f.get("pep_hydrophobic_moment", np.nan)
    logp = spec_f.get("acid_logp", np.nan)
    ionic = spec_f.get("ionic_strength_M", 0.0)

    sqrt_I = np.sqrt(ionic) if ionic and ionic > 0 else np.nan

    return {
        # H1: ion pairing scales with the product of charge and free anion
        "charge_x_free_anion": float(z * free_anion),
        "charge_x_free_anion_surface": float(z_surf * free_anion),
        # H2: permeant acid and cationic peptide reinforce each other
        "undissoc_x_charge": float(undissoc * z),
        "undissoc_x_hydrophobic": float(undissoc * hydro),
        # H4: Debye screening of the peptide-membrane attraction
        "charge_over_sqrt_I": float(z / sqrt_I) if sqrt_I and sqrt_I > 0 else np.nan,
        # Partitioning of the permeant form into the bilayer
        "undissoc_logp_product": float(undissoc * (10.0 ** logp))
        if np.isfinite(logp) else np.nan,
        # H3: driving force for proton delivery at the interface, where the
        # local undissociated fraction is higher than in bulk
        "permeant_flux_proxy": float(undissoc_surf - undissoc),
    }


def _environment_features(cond: Condition, pH_surface: float) -> dict[str, float]:
    cation = sconst.get_cation(cond.cation)
    divalent = (
        cond.acid_total_M * cond.fraction_as_salt / cation.charge
        if cation.charge >= 2 else 0.0
    )
    return {
        "pH": cond.pH,
        "pH_surface": pH_surface,
        "temperature_K": cond.temperature_K,
        "nacl_M": cond.nacl_M,
        "cation_charge": float(cation.charge),
        "divalent_cation_M": float(divalent),
        "target_gram_positive": float(cond.target_group == "gram_positive"),
        "target_gram_negative": float(cond.target_group == "gram_negative"),
        "target_fungus": float(cond.target_group == "fungus"),
    }


def featurise_one(
    cond: Condition,
    pka_scale: str = "thurlkill",
    peptide_obj: ion.Peptide | None = None,
) -> dict[str, float]:
    """Compute the full feature vector for one experimental condition."""
    pep = peptide_obj
    if pep is None:
        if cond.peptide in PEPTIDES:
            pep = PEPTIDES[cond.peptide]
        else:
            # Unknown peptide given as a raw sequence
            pep = ion.Peptide(name=cond.peptide, sequence=cond.peptide)

    pH_surface = ion.interfacial_pH(
        cond.pH, cond.surface_potential_mV, cond.temperature_K
    )

    feats: dict[str, float] = {}
    feats.update(_peptide_features(pep))
    feats.update(_peptide_ph_features(pep, cond.pH, pH_surface, pka_scale))
    spec = _speciation_features(cond, pH_surface)
    feats.update(spec)
    feats.update(_interaction_features(feats, spec))
    feats.update(_environment_features(cond, pH_surface))
    return feats


def featurise(
    conditions: Iterable[Condition],
    pka_scale: str = "thurlkill",
    n_jobs: int = 1,
    warn_unverified: bool = True,
) -> pd.DataFrame:
    """Featurise many conditions into a DataFrame.

    Emits a loud warning if any peptide sequence is still unverified, so that
    an unchecked sequence cannot quietly reach a published figure.
    """
    conds = list(conditions)
    if warn_unverified:
        pending = set(unverified()) & {c.peptide for c in conds}
        if pending:
            warnings.warn(
                "Featurising peptides whose sequences have NOT been verified "
                f"against UniProt: {sorted(pending)}. Run "
                "scripts/verify_sequences.py on the cluster before using these "
                "results for anything published.",
                UserWarning,
                stacklevel=2,
            )

    if n_jobs == 1 or len(conds) < 100:
        rows = [featurise_one(c, pka_scale) for c in conds]
    else:
        try:
            from joblib import Parallel, delayed
            rows = Parallel(n_jobs=n_jobs)(
                delayed(featurise_one)(c, pka_scale) for c in conds
            )
        except ImportError:
            logger.warning("joblib unavailable; falling back to serial featurisation")
            rows = [featurise_one(c, pka_scale) for c in conds]

    df = pd.DataFrame(rows)
    meta = pd.DataFrame([{
        "peptide": c.peptide, "acid": c.acid or "none",
        "target_group": c.target_group,
        "fraction_as_salt": c.fraction_as_salt, "cation": c.cation,
    } for c in conds])
    return pd.concat([meta, df], axis=1)


def design_grid(
    peptides: Sequence[str],
    acids: Sequence[str],
    ph_values: Sequence[float],
    acid_concentrations_M: Sequence[float],
    salt_fractions: Sequence[float] = (0.0, 0.5, 1.0),
    cations: Sequence[str] = ("Na",),
    nacl_M: Sequence[float] = (0.1,),
    temperature_K: Sequence[float] = (298.15,),
    target_group: str = "gram_positive",
) -> list[Condition]:
    """Full factorial grid of conditions.

    Used both to generate mechanistic predictions (the pivot path if the data
    audit comes back INSUFFICIENT) and to produce the response surfaces in the
    manuscript figures.
    """
    out: list[Condition] = []
    for p in peptides:
        for a in acids:
            for ph in ph_values:
                for c in acid_concentrations_M:
                    for fs in salt_fractions:
                        for cat in cations:
                            for salt in nacl_M:
                                for t in temperature_K:
                                    out.append(Condition(
                                        peptide=p, pH=float(ph), acid=a,
                                        acid_total_M=float(c),
                                        fraction_as_salt=float(fs),
                                        cation=cat, nacl_M=float(salt),
                                        temperature_K=float(t),
                                        target_group=target_group,
                                    ))
    return out


def feature_provenance() -> pd.DataFrame:
    """Table of every feature, its block, and the hypothesis it encodes.

    Goes into the manuscript supplement; a reviewer should be able to read why
    each column exists without reading the code.
    """
    hypotheses = {
        "charge_x_free_anion": "H1 ion pairing",
        "charge_x_free_anion_surface": "H1 ion pairing at the interface",
        "undissoc_x_charge": "H2 permeant-acid co-action",
        "undissoc_x_hydrophobic": "H2 permeant-acid co-action",
        "undissoc_logp_product": "H2 bilayer partitioning of the permeant form",
        "permeant_flux_proxy": "H3 interfacial proton enrichment",
        "pep_charge_surface": "H3 interfacial proton enrichment",
        "acid_undissoc_M_surface": "H3 interfacial proton enrichment",
        "pH_surface": "H3 interfacial proton enrichment",
        "charge_over_sqrt_I": "H4 Debye screening",
        "ionic_strength_M": "H4 Debye screening",
        "cation_charge": "H5 counter-ion specificity",
        "divalent_cation_M": "H5 counter-ion specificity",
        "acid_complexed_M": "H5 counter-ion specificity",
        "acid_pka1_shift": "activity correction vs thermodynamic pKa",
    }
    rows = []
    for block, feats in FEATURE_BLOCKS.items():
        for f in feats:
            rows.append({
                "feature": f,
                "block": block,
                "hypothesis": hypotheses.get(f, "descriptor"),
            })
    return pd.DataFrame(rows)
