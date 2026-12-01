#!/usr/bin/env python3
"""Generate every manuscript and supplementary table.

Each table is written twice: a CSV, which is the machine-readable version
that goes in the data deposit, and a Markdown rendering collected into one
supplementary document for pasting into a manuscript. Elsevier wants tables
as editable text rather than as images, so nothing here is rendered as a
picture.

Numbers go through the project's significant-figure rules, so a table never
reports more precision than the quantity carries. A table whose input has
not been produced is SKIPPED, named, and left out rather than filled in.

Main text:

  table1  acids, thermodynamic and conditional pKa   pka_shift_by_step.csv
  table2  validation against measured pKa            pka_validation.json
  table3  shelf life by product                      shelf_life_impact.json

Supplementary:

  tableS1  fitted parameters with 95% intervals   activity_correction_*.json
  tableS2  bias at representative food conditions bias_by_food_matrix.csv
  tableS3  pH and ionic-strength coverage in DBAASP   coverage_report.json

Usage
-----
    python scripts/make_tables.py
    python scripts/make_tables.py --outdir tables
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

import pandas as pd  # noqa: E402

from speciamp.report import interval, pct, sig  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger("tables")

R = REPO_ROOT / "reports"


class Missing(Exception):
    """An input this table needs has not been produced."""


def read_json(relative: str) -> dict:
    path = REPO_ROOT / relative
    if not path.is_file():
        raise Missing(relative)
    return json.loads(path.read_text())


def read_csv(name: str) -> pd.DataFrame:
    path = R / name
    if not path.is_file():
        raise Missing(f"reports/{name}")
    return pd.read_csv(path)


def to_markdown(df: pd.DataFrame, title: str, caption: str) -> str:
    """A Markdown table with its caption, for the supplementary document."""
    header = "| " + " | ".join(str(c) for c in df.columns) + " |"
    rule = "|" + "|".join("---" for _ in df.columns) + "|"
    body = "\n".join(
        "| " + " | ".join("" if pd.isna(v) else str(v) for v in row) + " |"
        for row in df.itertuples(index=False))
    return f"**{title}.** {caption}\n\n{header}\n{rule}\n{body}\n"


# ---------------------------------------------------------------------------
# Main text
# ---------------------------------------------------------------------------

_SUPER = {1: "\u207b", 2: "\u00b2\u207b", 3: "\u00b3\u207b"}


def _species(z) -> str:
    """HA, HA\u207b, HA\u00b2\u207b for the protonated species of charge z."""
    z = int(z)
    if z == 0:
        return "HA"
    return "HA" + _SUPER.get(abs(z), f"{abs(z)}-")


def table1() -> tuple:
    """Acids, with the conditional pKa at food-relevant ionic strengths."""
    shift = read_csv("pka_shift_by_step.csv")
    wide = shift.pivot_table(index=["acid", "step", "z_protonated",
                                    "pka_thermo"],
                             columns="ionic_strength_M",
                             values="pka_conditional").reset_index()
    out = pd.DataFrame({
        "Acid": wide["acid"],
        "Step": wide["step"].astype(int),
        # Charge notation, not an exponent: a charge of -2 is written with
        # the magnitude before the sign. Unicode superscripts render in Word
        # and in the CSV without needing rich-text markup.
        "Protonated species": [_species(z) for z in wide["z_protonated"]],
        "pKa (I = 0)": [sig(v, 4) for v in wide["pka_thermo"]],
    })
    for col in sorted(c for c in wide.columns
                      if isinstance(c, (int, float))):
        out[f"pKa' (I = {col:g} M)"] = [sig(v, 4) for v in wide[col]]
    out = out.sort_values(["Acid", "Step"]).reset_index(drop=True)
    caption = (
        "Thermodynamic and conditional acid dissociation constants for the "
        "acids considered. The conditional value is computed with the "
        "Davies activity model. Under that model the shift depends on the "
        "charge of the ionizing species and the ionic strength only, not on "
        "the identity of the acid, so every step with the same charge moves "
        "by the same amount at a given ionic strength.")
    return out, "Table 1", caption


def table2() -> tuple:
    """Validation against tabulated experimental pKa."""
    d = read_json("reports/pka_validation.json")
    rows = pd.DataFrame(d["rows"])
    out = pd.DataFrame({
        "Acid": rows["acid"],
        "Step": rows["step"].astype(int),
        "Measured pKa": [sig(v, 4) for v in rows["pka_meas"]],
        "Uncorrected": [sig(v, 4) for v in rows["pka_I0"]],
        "Corrected": [sig(v, 4) for v in rows["pka_pred"]],
        "Error, uncorrected": [f"{v:+.3f}" for v in rows["null_err"]],
        "Error, corrected": [f"{v:+.3f}" for v in rows["err"]],
    })
    caption = (
        f"Calculated against measured pKa for {d['n']} ionization steps at "
        f"I = {sig(d['target_ionic_strength'], 2)} M. RMSE falls from "
        f"{sig(d['rmse_uncorrected'])} to {sig(d['rmse_corrected'])}, "
        f"removing {pct(100 * d['fraction_error_removed'])} of the error. "
        "Every uncorrected error has the same sign, which is the signature "
        "of a systematic rather than a random discrepancy. Acids not "
        "validated for want of a tabulated value: "
        + (", ".join(d.get("not_validated") or []) or "none") + ".")
    return out, "Table 2", caption


def table3() -> tuple:
    """Shelf life under each treatment."""
    d = read_json("reports/shelf_life_impact.json")
    prods = pd.DataFrame(d["products"])

    def days(v):
        v = pd.to_numeric(v, errors="coerce")
        if pd.isna(v) or v == float("inf"):
            return "no growth predicted"
        return sig(v, 3)

    out = pd.DataFrame({
        "Product": prods["product"],
        "Acid": prods["acid"],
        "pH": [sig(v, 3) for v in prods["pH"]],
        "I (mol/L)": [sig(v, 2) for v in prods["ionic_strength_M"]],
        "[HA] corrected (mM)": [sig(v, 3)
                                for v in prods["undissoc_corrected_mM"]],
        "[HA] naive (mM)": [sig(v, 3) for v in prods["undissoc_naive_mM"]],
        "[HA] overestimated": [pct(v) for v in prods["overestimate_pct"]],
        "Days, corrected": [days(v) for v in prods["days_corrected"]],
        "Days, naive": [days(v) for v in prods["days_naive"]],
    })
    cfg = d.get("config") or {}
    caption = (
        f"Predicted time to a {cfg.get('log_increase')}-log increase at "
        f"{cfg.get('temp_c')} \u00b0C, under the activity-corrected and naive "
        "speciation treatments. The two treatments differ in the "
        "undissociated acid they infer from the same measured pH and ionic "
        "strength, and that difference propagates through an unchanged "
        "growth model. Where no growth is predicted the entry is given as "
        "such rather than as a number, since the two treatments then differ "
        "qualitatively and not by a percentage.")
    return out, "Table 3", caption


# ---------------------------------------------------------------------------
# Supplementary
# ---------------------------------------------------------------------------

def tableS1() -> tuple:
    """Fitted parameters with intervals, corrected against naive."""
    d = read_json("reports/activity_correction_experiment.json")
    e3 = d.get("E3_mechanistic") or {}
    params = e3.get("parameters") or {}
    if not params:
        raise Missing("E3_mechanistic.parameters in "
                      "reports/activity_correction_experiment.json")
    rows = []
    for name, p in params.items():
        cc, nc = p.get("corrected_ci95"), p.get("naive_ci95")
        rows.append({
            "Parameter": name,
            "True value": sig(p["true"], 4),
            "Corrected (95% CI)": (interval(p["corrected"], *cc) if cc
                                   else sig(p["corrected"], 4)),
            "Naive (95% CI)": (interval(p["naive"], *nc) if nc
                               else sig(p["naive"], 4)),
            "Naive CI excludes truth":
                {True: "yes", False: "no"}.get(
                    p.get("naive_ci_excludes_truth"), ""),
        })
    out = pd.DataFrame(rows)
    caption = (
        f"Parameters recovered from the same synthetic data under each "
        f"speciation treatment, with 95% intervals from the t distribution "
        f"on {e3.get('residual_dof')} residual degrees of freedom "
        f"({e3.get('n_obs')} observations). Goodness-of-fit is "
        f"indistinguishable between the two "
        f"(R-squared {sig(e3.get('r2_corrected'), 3)} against "
        f"{sig(e3.get('r2_naive'), 3)}), so no diagnostic available to a "
        "reader of the fit would reveal the difference in the parameters.")
    return out, "Table S1", caption


def tableS2() -> tuple:
    """Bias at representative food conditions."""
    df = read_csv("bias_by_food_matrix.csv")
    out = df.copy()
    for col in out.columns:
        if pd.api.types.is_float_dtype(out[col]):
            out[col] = [sig(v, 3) for v in out[col]]
    caption = (
        "Overestimate of undissociated acid at representative food "
        "conditions. All entries lie inside the inhibitory window, within "
        "which a relative error is bounded; values outside it are excluded "
        "because the ratio grows without limit as the undissociated "
        "fraction approaches zero.")
    return out, "Table S2", caption


def tableS3() -> tuple:
    """What DBAASP records about the conditions of each measurement."""
    d = read_json("data/interim/coverage_report.json")
    fields = [
        ("Activity records", "n_records"),
        ("Unique peptides", "n_peptides"),
        ("Stating pH at all", "n_with_explicit_ph"),
        ("pH from the curator-entered field", "n_records_structured_ph"),
        ("pH parsed from free text", "n_records_discrete_ph"),
        ("pH inferred from the medium name", "n_with_inferred_ph"),
        ("Stating ionic strength", "n_records_with_ionic_strength"),
        ("Stating both a curator pH and ionic strength",
         "n_records_structured_ph_and_ionic"),
        ("Peptides at >1 pH, medium-inferred included",
         "n_peptides_with_multiple_ph_incl_inferred"),
        ("Peptides at >1 pH, note ranges included",
         "n_peptides_with_multiple_ph"),
        ("Peptides at >1 pH, note-derived discrete included",
         "n_peptides_with_multiple_ph_discrete"),
        ("Peptides at >1 pH, curator field only",
         "n_peptides_with_multiple_ph_structured"),
    ]
    rows = [{"Quantity": label, "Count": f"{d[key]:,}"}
            for label, key in fields if isinstance(d.get(key), (int, float))]
    if not rows:
        raise Missing("no coverage counts in "
                      "data/interim/coverage_report.json")
    caption = (
        "Experimental conditions recorded alongside activity measurements "
        "in DBAASP. The last four rows are the same quantity counted four "
        "ways, and the gap between them is not noise: each step admits one "
        "further source of inferred pH, and only the last rests on a value "
        "a curator entered.")
    return pd.DataFrame(rows), "Table S3", caption


TABLES = {
    "table1": table1, "table2": table2, "table3": table3,
    "tableS1": tableS1, "tableS2": tableS2, "tableS3": tableS3,
}


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--outdir", default="tables")
    ap.add_argument("--only", nargs="+", choices=sorted(TABLES))
    args = ap.parse_args()

    outdir = REPO_ROOT / args.outdir
    outdir.mkdir(parents=True, exist_ok=True)
    wanted = args.only or sorted(TABLES, key=lambda k: (k[5:6] == "S", k))

    made, skipped, supplementary = 0, [], []
    for name in wanted:
        try:
            df, title, caption = TABLES[name]()
        except Missing as exc:
            skipped.append((name, str(exc)))
            log.warning("%-8s SKIPPED -- needs %s", name, exc)
            continue
        df.to_csv(outdir / f"{name}.csv", index=False)
        md = to_markdown(df, title, caption)
        (outdir / f"{name}.md").write_text(md)
        if title.startswith("Table S"):
            supplementary.append(md)
        log.info("%-8s %-10s %d rows x %d cols", name, title,
                 len(df), len(df.columns))
        made += 1

    if supplementary:
        doc = ["# Supplementary material", "",
               "Speciation-aware modelling of pH- and ionic-strength-"
               "dependent interactions between antimicrobial peptides and "
               "food-relevant organic acids", "",
               "Supplementary figures S1 to S3 are supplied as separate "
               "files. Supplementary tables follow.", ""]
        doc.extend(supplementary)
        (outdir / "supplementary.md").write_text("\n\n".join(doc) + "\n")
        log.info("")
        log.info("supplementary.md collects %d table(s)",
                 len(supplementary))

    log.info("")
    log.info("%d table(s) written to %s (CSV and Markdown)", made, outdir)
    if skipped:
        log.info("%d skipped, each needing an input that has not been "
                 "produced:", len(skipped))
        for name, why in skipped:
            log.info("    %-8s %s", name, why)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
