"""Regression tests for the measured-pKa validation.

The validation is the only place where this project is checked against values
it did not generate, so its headline numbers are pinned. If a change to the
activity model moves them, that should be a deliberate decision and not a
silent drift.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pytest

from speciamp.speciation.activity import conditional_pka

DATA = Path(__file__).resolve().parents[1] / "data" / "external" / "measured_pka.csv"


def _rows():
    with DATA.open() as fh:
        rdr = csv.DictReader(r for r in fh if not r.lstrip().startswith("#"))
        return list(rdr)


def test_dataset_present_and_sized():
    rows = _rows()
    assert len(rows) == 21, "validation set changed size unexpectedly"
    assert len({r["acid"] for r in rows}) == 12


def _errors():
    out = []
    for r in _rows():
        pred = conditional_pka(
            float(r["pka_I0"]), z_protonated=int(r["z_protonated"]),
            ionic_strength=0.1, model="davies")
        out.append((pred - float(r["pka_I0p1"]),
                    float(r["pka_I0"]) - float(r["pka_I0p1"])))
    return np.array([e[0] for e in out]), np.array([e[1] for e in out])


def test_correction_removes_most_of_the_error():
    err, nul = _errors()
    rmse = float(np.sqrt((err ** 2).mean()))
    rmse_null = float(np.sqrt((nul ** 2).mean()))
    assert rmse == pytest.approx(0.0558, abs=5e-4)
    assert rmse_null == pytest.approx(0.3710, abs=5e-4)
    assert 1.0 - rmse / rmse_null > 0.80, "correction must remove >80% of error"


def test_uncorrected_error_is_systematically_positive():
    """Ignoring ionic strength overestimates pKa at every step.

    This is the direction the whole project depends on: an overestimated pKa
    means an overestimated undissociated fraction. An earlier draft of the
    reporting script asserted the opposite sign, so it is pinned here.
    """
    _, nul = _errors()
    assert (nul > 0).all()


def test_correction_is_unbiased_after_the_fact():
    err, _ = _errors()
    assert abs(float(err.mean())) < 0.01, "residual should be scatter, not bias"


def test_accuracy_degrades_with_reactant_charge():
    """Davies is a mean-salt approximation; higher |z| should be worse."""
    by_z: dict[int, list[float]] = {}
    for r in _rows():
        pred = conditional_pka(
            float(r["pka_I0"]), z_protonated=int(r["z_protonated"]),
            ionic_strength=0.1, model="davies")
        by_z.setdefault(int(r["z_protonated"]), []).append(
            abs(pred - float(r["pka_I0p1"])))
    assert np.mean(by_z[0]) < np.mean(by_z[-1]) < np.mean(by_z[-2])
