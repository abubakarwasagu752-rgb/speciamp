"""Tests for the FINDINGS.md layout pass.

The document is a template with computed values substituted into
hand-wrapped lines, so a value one character longer than the author
expected pushes a line past the column the rest of the file keeps to. Two
such lines were found by eye before the wrapping was moved to the end of
rendering. These tests hold the invariant that matters: wrapping changes
whitespace and nothing else.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_reflow():
    spec = importlib.util.spec_from_file_location(
        "_summarize", REPO_ROOT / "scripts" / "summarize_results.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.reflow


@pytest.fixture(scope="module")
def reflow():
    return _load_reflow()


def test_tables_pass_through_untouched(reflow):
    """Re-wrapping a table row would destroy it."""
    row = ("| gamma_syn (true 15.00) | 15.05 [14.66, 15.43] | "
           "**12.57 [12.25, 12.90]** |")
    md = f"| | Corrected | Naive |\n|---|---|---|\n{row}\n"
    assert reflow(md, width=40) == md


def test_fenced_code_passes_through_untouched(reflow):
    md = ("```bash\n"
          "PYTHONPATH=src python scripts/train.py --models xgboost --n-jobs 8\n"
          "```\n")
    assert reflow(md, width=40) == md


def test_headings_and_blockquotes_pass_through(reflow):
    md = "## 2. A heading that is quite long indeed and must not be broken\n"
    assert reflow(md, width=30) == md


def test_prose_is_wrapped_to_the_width(reflow):
    para = ("Fit quality is indistinguishable, so nothing in a normal "
            "diagnostic would reveal the problem, yet the naive treatment "
            "understates the interaction strength by sixteen percent.")
    out = reflow(para + "\n", width=60)
    assert all(len(ln) <= 60 for ln in out.split("\n"))
    assert out.count("\n") >= 2


def test_wrapping_preserves_every_content_token(reflow):
    """The invariant: whitespace changes, content does not."""
    md = ("## Heading\n\n"
          "Some prose that is long enough to need wrapping at a narrow "
          "width and contains **bold** and `code` spans.\n\n"
          "| a | b |\n|---|---|\n| 1 | 2 |\n\n"
          "- a list item long enough to be wrapped onto another line too\n")
    before = md.split()
    after = reflow(md, width=40).split()
    assert before == after


def test_list_items_keep_a_hanging_indent(reflow):
    md = "- a list item long enough that it has to wrap onto a second line\n"
    out = reflow(md, width=30).split("\n")
    assert out[0].startswith("- ")
    assert out[1].startswith("  ")
    assert not out[1].startswith("- ")


def test_reflow_is_idempotent(reflow):
    """Running the pass twice must change nothing the second time.

    FINDINGS.md is regenerated on every run, so a pass that kept nudging
    lines would produce a diff on every commit with no change in content.
    """
    md = ("## 2. A finding\n\n"
          "Prose with an interpolated value like 15.05 [14.66, 15.43] that "
          "lands near the column limit and would otherwise overflow it.\n\n"
          "| a | b |\n|---|---|\n| 1 | 2 |\n\n"
          "- a list item long enough to be wrapped onto another line too\n")
    once = reflow(md)
    assert reflow(once) == once


def test_long_interpolated_values_cannot_overflow(reflow):
    """The defect this pass exists to prevent.

    A value wider than the template author assumed used to push a line to 97
    columns. Whatever the substituted width, prose comes back inside it.
    """
    for value in ("0.5", "15.047 [14.664, 15.431]", "2.1e-07",
                  "123456.789 [123456.000, 123457.000]"):
        para = (f"The fitted parameter was {value} under the corrected "
                "speciation treatment, against the generating value.")
        out = reflow(para + "\n", width=78)
        assert all(len(ln) <= 78 for ln in out.split("\n")), value
