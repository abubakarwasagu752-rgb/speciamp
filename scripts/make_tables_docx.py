#!/usr/bin/env python3
"""Combine every manuscript and supplementary table into one Word document.

The tables are not rebuilt here. This imports the definitions from
make_tables.py and renders what they return, so the .docx, the CSVs and the
Markdown cannot disagree: a change to a table or its caption appears in all
three the next time each is generated.

Numbers arrive already formatted by the project's significant-figure rules.
Nothing here reformats them, because a second rounding would silently
contradict the CSVs that accompany the deposit.

A table whose input report has not been produced is listed on a final page
rather than omitted in silence, so a missing table is visible in the document
itself and not only in this script's output.

Usage
-----
    python scripts/make_tables_docx.py
    python scripts/make_tables_docx.py --out manuscript_tables.docx
"""

from __future__ import annotations

import argparse
import importlib.util
import logging
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger("tables-docx")

TITLE = ("Speciation-Aware Modelling of pH- and Ionic-Strength-Dependent "
         "Interactions Between Antimicrobial Peptides and Food-Relevant "
         "Organic Acids")
AUTHORS = "Saadu, A., Jongruja, N."

# Elsevier recommends Arial or Helvetica; Liberation Sans is metrically
# identical to Arial where Arial is unavailable, but Word substitutes on the
# reader's machine, so the document asks for Arial by name.
BODY_FONT = "Arial"
BODY_PT = 9.0
CAPTION_PT = 9.0
HEADER_FILL = "D9D9D9"


def load_make_tables():
    spec = importlib.util.spec_from_file_location(
        "_make_tables", REPO_ROOT / "scripts" / "make_tables.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def style_document(doc) -> None:
    from docx.shared import Pt

    normal = doc.styles["Normal"]
    normal.font.name = BODY_FONT
    normal.font.size = Pt(BODY_PT)
    # Word stores the East Asian font separately; without this it falls back
    # to a different face for any character it classifies as such.
    rpr = normal.element.get_or_add_rPr()
    rfonts = rpr.get_or_add_rFonts()
    rfonts.set(
        "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}eastAsia",
        BODY_FONT)


def shade(cell, fill: str) -> None:
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn

    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), fill)
    cell._tc.get_or_add_tcPr().append(shd)


def add_caption(doc, title: str, caption: str):
    from docx.shared import Pt

    para = doc.add_paragraph()
    para.paragraph_format.space_after = Pt(4)
    run = para.add_run(f"{title}. ")
    run.bold = True
    run.font.size = Pt(CAPTION_PT)
    rest = para.add_run(caption)
    rest.font.size = Pt(CAPTION_PT)
    return para


def add_table(doc, df):
    from docx.enum.table import WD_TABLE_ALIGNMENT
    from docx.shared import Pt

    table = doc.add_table(rows=1, cols=len(df.columns))
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER

    header = table.rows[0].cells
    for i, column in enumerate(df.columns):
        header[i].text = ""
        run = header[i].paragraphs[0].add_run(str(column))
        run.bold = True
        run.font.size = Pt(BODY_PT)
        shade(header[i], HEADER_FILL)

    for row in df.itertuples(index=False):
        cells = table.add_row().cells
        for i, value in enumerate(row):
            cells[i].text = ""
            text = "" if value is None else str(value)
            # pandas renders a missing value as the string "nan"; an empty
            # cell is honest where a three-letter word is not.
            if text.lower() in ("nan", "none"):
                text = ""
            run = cells[i].paragraphs[0].add_run(text)
            run.font.size = Pt(BODY_PT)
    return table


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="tables/manuscript_tables.docx")
    ap.add_argument("--landscape", action="store_true",
                    help="wide tables fit better on a landscape page")
    args = ap.parse_args()

    try:
        from docx import Document
        from docx.enum.section import WD_ORIENT
        from docx.enum.text import WD_BREAK
        from docx.shared import Inches, Pt
    except ImportError:
        log.error("python-docx is not installed. Install it with:")
        log.error("    pip install python-docx")
        return 2

    mt = load_make_tables()
    doc = Document()
    style_document(doc)

    section = doc.sections[0]
    if args.landscape:
        section.orientation = WD_ORIENT.LANDSCAPE
        section.page_width, section.page_height = (
            section.page_height, section.page_width)
    for side in ("left_margin", "right_margin", "top_margin", "bottom_margin"):
        setattr(section, side, Inches(0.8))

    heading = doc.add_paragraph()
    run = heading.add_run("Tables")
    run.bold = True
    run.font.size = Pt(14)
    sub = doc.add_paragraph()
    sub_run = sub.add_run(TITLE)
    sub_run.italic = True
    sub_run.font.size = Pt(10)
    doc.add_paragraph(AUTHORS).runs[0].font.size = Pt(9)

    order = sorted(mt.TABLES, key=lambda k: (k[5:6] == "S", k))
    made, skipped = [], []

    for i, name in enumerate(order):
        try:
            df, title, caption = mt.TABLES[name]()
        except mt.Missing as exc:
            skipped.append((name, str(exc)))
            log.warning("%-8s SKIPPED -- needs %s", name, exc)
            continue
        if made:
            doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)
        add_caption(doc, title, caption)
        add_table(doc, df)
        log.info("%-8s %-10s %d rows x %d cols", name, title,
                 len(df), len(df.columns))
        made.append(title)
        del i

    if skipped:
        doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)
        para = doc.add_paragraph()
        note = para.add_run("Tables not included")
        note.bold = True
        for name, why in skipped:
            doc.add_paragraph(
                f"{name}: the report it is built from has not been "
                f"produced ({why}). Run the pipeline step that writes it, "
                "then regenerate this document.")

    out = REPO_ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    doc.save(out)

    log.info("")
    log.info("%d table(s) -> %s", len(made), out)
    if skipped:
        log.info("%d table(s) missing and listed on the last page: %s",
                 len(skipped), ", ".join(n for n, _ in skipped))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
