"""Curated library of food-relevant and reference antimicrobial peptides.

Scope
-----
Two groups are included deliberately:

*Food-relevant actives* -- bacteriocins and biopreservatives that are either
approved food additives or realistic candidates (nisin A/Z, pediocin PA-1,
lacticin 3147, enterocin A, sakacin P, leucocin A, microcin J25,
epsilon-poly-L-lysine, lactoferricin B). These are the peptides the model is
meant to serve.

*pH-mechanism references* -- well-characterised peptides whose pH dependence is
documented, spanning a wide range of histidine content (clavanin A with four
histidines at one extreme, magainin 2 and melittin with little or no
pH-switching at the other). These anchor the histidine-driven charge-switching
signal that the model is built to detect, and they give the ablation study a
mechanistic contrast rather than a purely statistical one.

Provenance warning
------------------
Every entry carries ``sequence_verified``. Entries are shipped as ``False``
until ``scripts/verify_sequences.py`` has checked them against UniProt and
DBAASP, which requires network access the build sandbox does not have. **Run
that script on the cluster before using this library for any published
result.** It rewrites this module's verification status into
``data/external/sequence_verification.json`` and fails loudly on mismatches.
"""

from __future__ import annotations

from .ionization import Peptide

# ---------------------------------------------------------------------------
# Lantibiotics (Class I bacteriocins)
# ---------------------------------------------------------------------------
# Thioether-bridged cysteines are declared in blocked_cys: lanthionine and
# methyllanthionine rings remove the free thiol, so these residues must not be
# counted as ionizable. Standard charge calculators get nisin wrong for exactly
# this reason.

_PEPTIDES: list[Peptide] = [
    Peptide(
        name="nisin_A",
        sequence="ITSISLCTPGCKTGALMGCNMKTATCHCSIHVSK",
        blocked_cys=(6, 10, 18, 25, 27),
        notes=(
            "Lantibiotic, E234. Rings A-E via lanthionine/methyllanthionine. "
            "Dhb2, Dha5, Dha33 are dehydrated residues: they do not change "
            "formal charge but do raise local hydrophobicity relative to the "
            "Ser/Thr they replace. Two histidines (27, 31) give nisin A a "
            "genuine charge switch across the food pH window."
        ),
        uniprot="P13068",
        source="Gross & Morell 1971; UniProt P13068 (mature 34-mer)",
        sequence_verified=True,  # Gate 1: SUBSTRING match vs UniProt
    ),
    Peptide(
        name="nisin_Z",
        sequence="ITSISLCTPGCKTGALMGCNMKTATCNCSIHVSK",
        blocked_cys=(6, 10, 18, 25, 27),
        notes=(
            "Natural variant: His27 -> Asn27 relative to nisin A. Removes one "
            "titratable histidine, which is why nisin Z is more soluble at "
            "neutral pH while retaining comparable activity. The A/Z pair is "
            "the cleanest natural experiment available for isolating the "
            "histidine contribution to pH-dependent behaviour."
        ),
        uniprot="P29559",
        source="Mulders et al. 1991; UniProt P29559",
        sequence_verified=True,  # Gate 1: SUBSTRING match vs UniProt
    ),
    Peptide(
        name="lacticin_3147_A1",
        sequence="CSTNTFSLSDYWGNNGAWCTLTHECMAWCK",
        blocked_cys=(0, 18, 24, 28),
        notes="Two-peptide lantibiotic, component A1 (LtnA1).",
        source="Ryan et al. 1999",
    ),
    Peptide(
        name="lacticin_3147_A2",
        sequence="TTPATPAISILSAYISTNTCPTTKCTRAC",
        blocked_cys=(19, 24, 28),
        notes="Two-peptide lantibiotic, component A2 (LtnA2).",
        source="Ryan et al. 1999",
    ),
]

# ---------------------------------------------------------------------------
# Class IIa pediocin-like bacteriocins
# ---------------------------------------------------------------------------
# These share the YGNGV 'pediocin box' and carry disulfide bridges; bridged
# cysteines are again non-ionizable.

_PEPTIDES += [
    Peptide(
        name="pediocin_PA1",
        sequence="KYYGNGVTCGKHSCSVDWGKATTCIINNGAMAWATGGHQGNHKC",
        blocked_cys=(8, 13, 23, 43),
        notes=(
            "Class IIa, commercialised as a fermentate. Disulfides C9-C14 and "
            "C24-C44. Three histidines make it a useful pH-dependence contrast "
            "against nisin."
        ),
        uniprot="P29430",
        source="Henderson et al. 1992; UniProt P29430",
        sequence_verified=True,  # Gate 1: SUBSTRING match vs UniProt
    ),
    Peptide(
        name="enterocin_A",
        sequence="TTHSGKYYGNGVYCTKNKCTVDWAKATTCIAGMSIGGFLGGAIPGKC",
        blocked_cys=(13, 18, 28, 46),
        notes="Class IIa from Enterococcus faecium.",
        uniprot="Q47784",
        source=(
            "Aymerich, Holo, Havarstein, Hugas, Garriga & Nes 1996, "
            "Appl Environ Microbiol 62:1676-1682. Accession corrected from "
            "Q47765 to Q47784 (BactiBase BAC088) after Gate 1 reported a "
            "position-1 mismatch. The mature peptide follows an 18-residue "
            "leader, so expect a SUBSTRING match at offset 18."
        ),
    ),
    Peptide(
        name="sakacin_P",
        sequence="KYYGNGVHCGKHSCTVDWGTAIGNIGNNAAANWATGGNAGWNK",
        blocked_cys=(8, 13),
        notes="Class IIa from Lactobacillus sakei.",
        source="Tichaczek et al. 1994",
    ),
    Peptide(
        name="leucocin_A",
        sequence="KYYGNGVHCTKSGCSVNWGEAFSAGVHRLANGGNGFW",
        blocked_cys=(8, 13),
        notes="Class IIa from Leuconostoc gelidum.",
        uniprot="P34034",
        source="Hastings et al. 1991",
        sequence_verified=True,  # Gate 1: SUBSTRING match vs UniProt
    ),
]

# ---------------------------------------------------------------------------
# Other food-relevant antimicrobials
# ---------------------------------------------------------------------------

_PEPTIDES += [
    Peptide(
        name="microcin_J25",
        sequence="GGAGHVPEYFVGIGTPISFYG",
        notes=(
            "Lasso peptide; threaded macrolactam topology. Active against "
            "Gram-negatives, and reported to combine with citric and lactic "
            "acid, which makes it directly relevant to this project."
        ),
        uniprot="Q9X2V7",
        source="Salomon & Farias 1992; Bayro et al. 2003",
        sequence_verified=True,  # Gate 1: SUBSTRING match vs UniProt
    ),
    Peptide(
        name="lactoferricin_B",
        sequence="FKCRRWQWRMKKLGAPSITCVRRAF",
        blocked_cys=(2, 19),
        notes=(
            "Pepsin-derived fragment of bovine lactoferrin; one disulfide. "
            "Strongly cationic, widely studied as a food antimicrobial."
        ),
        source="Bellamy et al. 1992",
    ),
    Peptide(
        name="epsilon_polylysine_30",
        sequence="",
        n_residues_explicit=30,
        n_term_blocked=True,
        c_term_amidated=True,
        extra_cationic=((30, 9.0), (1, 10.5)),
        extra_anionic=((1, 3.6),),
        is_polymer=True,
        n_repeats=30,
        notes=(
            "epsilon-poly-L-lysine, 25-35 L-Lys linked through the epsilon-amino "
            "and alpha-carboxyl groups. CRITICAL: the polymerisation consumes "
            "the epsilon-amino groups, leaving every alpha-amino group free. "
            "Treating it as a standard poly-K sequence assigns the wrong pKa "
            "(10.5 instead of ~9.0) to 30 groups and badly misstates the "
            "charge below pH 9. Declared here via explicit ionizable groups: "
            "30 free alpha-amino (pKa ~9.0), one terminal epsilon-amino, one "
            "terminal alpha-carboxyl. Sequence descriptors (GRAVY, hydrophobic "
            "moment) are undefined for it and return NaN by design."
        ),
        source="Shima & Sakai 1977; Hiraki 2000",
    ),
]

# ---------------------------------------------------------------------------
# pH-mechanism reference peptides
# ---------------------------------------------------------------------------

_PEPTIDES += [
    Peptide(
        name="clavanin_A",
        sequence="VFQFLGKIIHHVGNFVHGFSHVF",
        c_term_amidated=True,
        notes=(
            "Four histidines; the canonical acid-optimum AMP. Its activity "
            "rises sharply below pH 6 as those histidines protonate. The "
            "strongest positive control available for the charge-switching "
            "term in the model."
        ),
        uniprot="P80710",
        source=(
            "Lee, Zhao, Cho, Harwig, Cooper & Lehrer 1997, FEBS Lett 400:158-162. "
            "Accession corrected from P81175 to P80710 after Gate 1 reported a "
            "position-1 mismatch: P81175 is a different Styela clava protein "
            "(starts YQLESQ). The 23-residue sequence itself was confirmed "
            "correct against the primary reference."
        ),
    ),
    Peptide(
        name="magainin_2",
        sequence="GIGKFLHSAKKFGKAFVGEIMNS",
        notes="One histidine; weak pH switching. Negative control.",
        uniprot="P11006",
        source="Zasloff 1987",
        sequence_verified=True,  # Gate 1: SUBSTRING match vs UniProt
    ),
    Peptide(
        name="LL37",
        sequence="LLGDFFRKSKEKIGKEFKRIVQRIKDFLRNLVPRTES",
        notes=(
            "Human cathelicidin. No histidine, several acidic residues, so its "
            "charge varies mainly through Asp/Glu in the acidic range."
        ),
        uniprot="P49913",
        source="Gudmundsson et al. 1996",
        sequence_verified=True,  # Gate 1: SUBSTRING match vs UniProt
    ),
    Peptide(
        name="melittin",
        sequence="GIGAVLKVLTTGLPALISWIKRKRQQ",
        c_term_amidated=True,
        notes="No histidine, no acidic residues; nearly pH-invariant charge.",
        uniprot="P01501",
        source="Habermann & Jentsch 1967",
        sequence_verified=True,  # Gate 1: SUBSTRING match vs UniProt
    ),
    Peptide(
        name="indolicidin",
        sequence="ILPWKWPWWPWRR",
        c_term_amidated=True,
        notes="Trp-rich, short, no histidine. Hydrophobicity contrast.",
        uniprot="P33046",
        source="Selsted et al. 1992",
        sequence_verified=True,  # Gate 1: SUBSTRING match vs UniProt
    ),
    Peptide(
        name="buforin_II",
        sequence="TRSSRAGLQFPVGRVHRLLRK",
        notes="Histone H2A fragment; one histidine, strongly cationic.",
        source="Park et al. 1996",
    ),
]


PEPTIDES: dict[str, Peptide] = {p.name: p for p in _PEPTIDES}


def get_peptide(name: str) -> Peptide:
    """Look up a peptide by name, case-insensitively."""
    key = name.strip().lower().replace("-", "_").replace(" ", "_")
    for k, v in PEPTIDES.items():
        if k.lower() == key:
            return v
    raise KeyError(f"Unknown peptide {name!r}. Known: {sorted(PEPTIDES)}")


def list_peptides() -> list[str]:
    return sorted(PEPTIDES)


def unverified() -> list[str]:
    """Names of peptides whose sequence has not yet been checked against UniProt.

    The feature pipeline calls this and emits a warning, so an unverified
    sequence cannot quietly reach a published figure.
    """
    return sorted(n for n, p in PEPTIDES.items() if not p.sequence_verified)
