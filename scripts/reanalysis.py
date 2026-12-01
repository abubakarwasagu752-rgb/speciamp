"""Re-analysis of published parameters, and an activity-model sensitivity.

Two questions are answered here, both raised against the synthetic
propagation result of ``mechanistic_fit.py``.

1. Does the bias affect any *published* parameter, or only a simulated one?
   The minimum inhibitory concentration of undissociated acid, MIC_u, is not
   measured but computed: total acid is added, pH is measured, and
   Henderson-Hasselbalch with a thermodynamic pKa yields the [HA] at which
   growth ceases. An overestimate of [HA] by a factor f therefore inflates
   the reported MIC_u by the same factor, so a published value can be
   corrected exactly without refitting growth curves.

2. Is the reported bias an artefact of applying the Davies equation near
   its limit of validity? The same shift is recomputed with the Pitzer
   ion-interaction model, which is valid to several molal.

Usage
-----
    python scripts/reanalysis.py
    python scripts/reanalysis.py --ionic-strength 0.15
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

import pandas as pd  # noqa: E402

from speciamp.speciation.activity import (  # noqa: E402
    DAVIES_VALID_MAX_I,
    conditional_pka,
    davies_peak_ionic_strength,
    log_gamma,
)
from speciamp.speciation.pitzer import (  # noqa: E402
    mean_activity_coefficient,
)

#: Published MIC_u for Listeria monocytogenes, with the acid's thermodynamic
#: pKa and the conditions under which the value was determined.
PUBLISHED_MIC_U = [
    {"acid": "acetic", "pka": 4.756, "mic_u_mM": 18.3, "pH": 5.3,
     "matrix": "BHI broth", "ionic_strength_M": 0.15},
    {"acid": "propionic", "pka": 4.874, "mic_u_mM": 9.8, "pH": 5.3,
     "matrix": "BHI broth", "ionic_strength_M": 0.15},
    {"acid": "lactic", "pka": 3.860, "mic_u_mM": 6.8, "pH": 5.3,
     "matrix": "BHI broth", "ionic_strength_M": 0.15},
]

#: Matrices to which a broth-calibrated parameter might be transferred.
TRANSFER_MATRICES = [
    {"matrix": "BHI broth (calibration)", "pH": 5.3, "ionic_strength_M": 0.15},
    {"matrix": "zucchini puree", "pH": 5.0, "ionic_strength_M": 0.10},
    {"matrix": "bearnaise sauce", "pH": 4.8, "ionic_strength_M": 0.20},
    {"matrix": "fresh soft cheese", "pH": 5.2, "ionic_strength_M": 0.15},
    {"matrix": "cured ready-to-eat meat", "pH": 6.2, "ionic_strength_M": 0.34},
    {"matrix": "brined vegetables", "pH": 3.8, "ionic_strength_M": 0.50},
]

#: Mean ionic activity coefficients of NaCl at 25 C (Robinson & Stokes 1959).
NACL_MEASURED = {0.1: 0.778, 0.2: 0.735, 0.3: 0.710,
                 0.5: 0.681, 0.7: 0.667, 1.0: 0.657}


def undissociated_fraction(pka: float, pH: float) -> float:
    return 1.0 / (1.0 + 10.0 ** (pH - pka))


def overestimate_factor(pka: float, pH: float, ionic_strength: float) -> float:
    """How far the thermodynamic calculation overstates [HA].

    A pH meter reads activity, not concentration, so the measured pH already
    carries gamma_H. Writing the dissociation in terms of the measured
    quantity,

        [A]/[HA] = 10^(pH - pKa) * gamma_HA / gamma_A

    the proton activity coefficient cancels and the effective shift is
    log10(gamma_A) - log10(gamma_HA): ONE activity coefficient, not the two
    that appear in the conditional pKa. Assigning unit activity to the
    neutral species leaves log10(gamma_A).

    Using the conditional pKa directly against a measured pH would double
    the shift and overstate the correction by roughly a factor of two. The
    form below agrees with the full speciation solver to about 1%, the
    residual being the anion's own contribution to ionic strength.
    """
    gamma_a = 10.0 ** log_gamma(1, ionic_strength)
    ratio = 10.0 ** (pH - pka)
    naive = 1.0 / (1.0 + ratio)
    corrected = 1.0 / (1.0 + ratio / gamma_a)
    return naive / corrected


def corrected_mic_table(entries: list[dict]) -> pd.DataFrame:
    rows = []
    for e in entries:
        f = overestimate_factor(e["pka"], e["pH"], e["ionic_strength_M"])
        corrected = e["mic_u_mM"] / f
        rows.append({
            "acid": e["acid"], "pka": e["pka"], "matrix": e["matrix"],
            "pH": e["pH"], "ionic_strength_M": e["ionic_strength_M"],
            "factor_f": f, "published_mic_u_mM": e["mic_u_mM"],
            "corrected_mic_u_mM": corrected,
            "change_pct": 100.0 * (corrected / e["mic_u_mM"] - 1.0),
        })
    return pd.DataFrame(rows)


def transfer_table(pka: float, matrices: list[dict]) -> pd.DataFrame:
    """Residual error when a broth-calibrated MIC_u is used elsewhere."""
    base = overestimate_factor(pka, matrices[0]["pH"],
                               matrices[0]["ionic_strength_M"])
    rows = []
    for m in matrices:
        f = overestimate_factor(pka, m["pH"], m["ionic_strength_M"])
        rows.append({**m, "factor_f": f, "residual_ratio": f / base,
                     "residual_pct": 100.0 * (f / base - 1.0)})
    return pd.DataFrame(rows)


def mic_sensitivity(entry: dict, grid: list[float]) -> pd.DataFrame:
    """How the correction depends on the estimated ionic strength."""
    rows = []
    for ionic_strength in grid:
        f = overestimate_factor(entry["pka"], entry["pH"], ionic_strength)
        rows.append({"ionic_strength_M": ionic_strength, "factor_f": f,
                     "corrected_mic_u_mM": entry["mic_u_mM"] / f})
    return pd.DataFrame(rows)


def pitzer_validation() -> pd.DataFrame:
    rows = []
    for molality, measured in sorted(NACL_MEASURED.items()):
        got = mean_activity_coefficient(molality, "NaCl")
        rows.append({"molality_mol_kg": molality, "pitzer_gamma": got,
                     "measured_gamma": measured,
                     "deviation_pct": 100.0 * (got - measured) / measured})
    return pd.DataFrame(rows)


def activity_model_comparison(grid: list[float]) -> pd.DataFrame:
    """pKa shift under Davies and under Pitzer.

    The shift is ``2 log10 gamma`` for a 1:1 background electrolyte with unit
    activity assigned to the undissociated species, so it depends on ionic
    strength alone and not on the identity of the acid.
    """
    rows = []
    for ionic_strength in grid:
        # One activity coefficient, for the reason given in
        # overestimate_factor: the measured pH already carries gamma_H.
        davies = log_gamma(1, ionic_strength)
        pitzer = math.log10(mean_activity_coefficient(ionic_strength))
        rows.append({
            "ionic_strength_M": ionic_strength,
            "shift_davies": davies, "shift_pitzer": pitzer,
            "pitzer_larger_by_pct": 100.0 * (abs(pitzer) - abs(davies))
            / abs(davies),
        })
    return pd.DataFrame(rows)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ionic-strength", type=float, default=0.15,
                    help="estimated ionic strength of BHI broth, mol/L")
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "reports")
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)

    entries = [{**e, "ionic_strength_M": args.ionic_strength}
               for e in PUBLISHED_MIC_U]
    mic = corrected_mic_table(entries)
    transfer = transfer_table(4.756, TRANSFER_MATRICES)
    sens = mic_sensitivity(entries[0], [0.10, 0.12, 0.15, 0.18, 0.20])
    valid = pitzer_validation()
    compare = activity_model_comparison(
        [0.05, 0.10, 0.15, 0.20, 0.30, davies_peak_ionic_strength(),
         0.40, DAVIES_VALID_MAX_I, 0.60, 0.80, 1.00])

    for name, frame in [("published_mic_u_corrected", mic),
                        ("mic_u_transfer_residual", transfer),
                        ("mic_u_ionic_strength_sensitivity", sens),
                        ("pitzer_validation", valid),
                        ("activity_model_comparison", compare)]:
        frame.to_csv(args.out / f"{name}.csv", index=False)

    pd.set_option("display.width", 120)
    print("Published MIC_u for Listeria monocytogenes, speciation corrected")
    print(mic.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print()
    print("Residual error of a broth-calibrated MIC_u (acetic acid)")
    print(transfer.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print()
    print("Sensitivity to the broth ionic-strength estimate (acetic acid)")
    print(sens.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print()
    print("Pitzer implementation against measured NaCl (Robinson & Stokes)")
    print(valid.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    worst = valid["deviation_pct"].abs().max()
    print(f"  worst deviation: {worst:.2f}%")
    print()
    print("pKa shift: Davies against Pitzer")
    print(compare.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    one_signed = (compare["pitzer_larger_by_pct"] >= 0).all()
    print(f"  Pitzer gives the larger shift throughout: {one_signed}")
    print()
    print(f"Wrote 5 tables to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
