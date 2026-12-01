"""Tests for figure and table generation.

These do not check that a figure looks right, which needs an eye. They check
the two things that silently produce a wrong manuscript: a figure drawn from
numbers that were not read from a report, and a label that states something
the data does not say.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import matplotlib
import pytest

matplotlib.use("Agg")

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load(name: str):
    spec = importlib.util.spec_from_file_location(
        f"_{name}", REPO_ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def figs():
    return _load("make_figures")


@pytest.fixture(scope="module")
def tabs():
    return _load("make_tables")


# ---------------------------------------------------------------------------
# Style
# ---------------------------------------------------------------------------

def test_style_turns_gridlines_off():
    """Requested explicitly, and easy to lose to a library default."""
    from speciamp.viz import elsevier as E

    E.apply_style()
    assert matplotlib.rcParams["axes.grid"] is False


def test_figures_are_drawn_at_true_column_width():
    """Not scaled afterwards, or the 7 pt text stops being 7 pt.

    A tight bounding box would trim the figure below the requested width and
    the journal would scale it back up, multiplying every font size by the
    same factor.
    """
    from speciamp.viz import elsevier as E

    E.apply_style()
    assert matplotlib.rcParams["savefig.bbox"] is None
    fig = E.figure("single")
    assert fig.get_figwidth() == pytest.approx(90 / 25.4, rel=1e-9)
    matplotlib.pyplot.close(fig)


def test_elsevier_widths_and_resolutions_are_the_published_ones():
    from speciamp.viz import elsevier as E

    assert E.WIDTH_MM == {"minimal": 30.0, "single": 90.0,
                          "onehalf": 140.0, "double": 190.0}
    assert E.DPI == {"halftone": 300, "combination": 500, "line": 1000}


def test_font_resolution_reports_what_it_picked():
    """A silent fall back to a wider font changes every label."""
    from speciamp.viz import elsevier as E

    family, note = E.resolve_font()
    assert family
    assert note
    if family not in ("Arial", "Helvetica", "Liberation Sans", "Nimbus Sans",
                      "Helvetica Neue"):
        assert "NOT metrically compatible" in note


def test_save_figure_rejects_an_unknown_artwork_kind():
    """The kind sets the resolution, so a typo must not default silently."""
    from speciamp.viz import elsevier as E

    E.apply_style()
    fig = E.figure("single")
    with pytest.raises(ValueError, match="kind must be"):
        E.save_figure(fig, "x", "/tmp/_never", kind="lineart")
    matplotlib.pyplot.close(fig)


# ---------------------------------------------------------------------------
# Charge notation
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(("z", "expected"), [
    (0, "HA"),
    (-1, "HA$^{-}$"),
    (-2, "HA$^{2-}$"),
    (-3, "HA$^{3-}$"),
])
def test_species_label_uses_chemical_charge_notation(figs, z, expected):
    """A charge of -2 is HA^{2-}, not HA^{-2}.

    The first version of these figures wrote HA^{-1} and HA^{-2} on every
    axis where the species appeared, which reads as an exponent.
    """
    assert figs.species_label(z) == expected


def test_species_label_never_emits_a_negative_exponent(figs):
    for z in range(0, -5, -1):
        assert "^{-" + str(abs(z)) not in figs.species_label(z)


# ---------------------------------------------------------------------------
# Refusing to invent
# ---------------------------------------------------------------------------

def test_a_figure_with_no_input_raises_missing_rather_than_drawing(figs,
                                                                   tmp_path):
    """A figure is evidence; one drawn from remembered numbers is not."""
    original = figs.R
    try:
        figs.R = tmp_path  # an empty reports directory
        for name in ("fig1", "fig2", "fig3", "fig4"):
            with pytest.raises(figs.Missing):
                figs.FIGURES[name]()
    finally:
        figs.R = original


def test_a_table_with_no_input_raises_missing(tabs, tmp_path):
    original = tabs.R
    try:
        tabs.R = tmp_path
        with pytest.raises(tabs.Missing):
            tabs.TABLES["table1"]()
    finally:
        tabs.R = original


def test_every_figure_declares_an_artwork_kind(figs):
    """Wrong kind means wrong dpi, which production rejects, not review."""
    from speciamp.viz import elsevier as E

    E.apply_style()
    for name, fn in figs.FIGURES.items():
        try:
            fig, kind, _ = fn()
        except figs.Missing:
            continue
        assert kind in E.DPI, f"{name} declared {kind!r}"
        matplotlib.pyplot.close(fig)


def test_the_heatmap_figure_is_combination_not_line_art(figs):
    """A figure containing an image is combination art at 500 dpi.

    Declaring it line art would ask for 1000 dpi over a rasterised image,
    which inflates the file without adding information.
    """
    from speciamp.viz import elsevier as E

    E.apply_style()
    try:
        fig, kind, _ = figs.FIGURES["fig1"]()
    except figs.Missing:
        pytest.skip("bias_map.csv not produced")
    assert kind == "combination"
    assert E.DPI[kind] == 500
    matplotlib.pyplot.close(fig)


# ---------------------------------------------------------------------------
# Titles and captions
# ---------------------------------------------------------------------------

def test_every_figure_has_a_title_and_a_caption(figs):
    """Including the supplementary ones, which are easy to forget."""
    for name in figs.FIGURES:
        assert name in figs.TITLES, name
        assert name in figs.CAPTIONS, name
        assert name in figs.NUMBERS, name
        assert figs.TITLES[name].strip()
        # A caption carries the information needed to read the figure
        # without the body text, so a one-line stub is not enough.
        assert len(figs.CAPTIONS[name]) > 120, name


def test_captions_open_with_the_title(figs):
    """So the caption and the on-figure title cannot drift apart."""
    for name, caption in figs.CAPTIONS.items():
        title = figs.TITLES[name]
        # Compare with the LaTeX stripped, since the title may carry maths
        # that the caption spells differently.
        plain = (title.replace("$", "").replace("\\mathrm", "")
                 .replace("{", "").replace("}", "").replace("_", ""))
        head = caption[:len(plain) + 10].replace("$", "").replace(
            "\\mathrm", "").replace("{", "").replace("}", "").replace("_", "")
        assert head.lower().startswith(plain.lower()[:28]), name


def test_multi_panel_figures_use_a_suptitle_not_an_axes_title(figs):
    """An axes title on a two-panel figure labels only one panel."""
    source = (REPO_ROOT / "scripts" / "make_figures.py").read_text()
    assert "fig.suptitle(TITLES[name]" in source
    assert "ax.set_title(TITLES" not in source


def test_titles_can_be_turned_off_for_submission(figs):
    """Elsevier sets the caption below the artwork and wants no title on it."""
    source = (REPO_ROOT / "scripts" / "make_figures.py").read_text()
    assert '"--no-titles"' in source
    assert 'dest="titles"' in source


def test_shelf_life_axis_names_the_log_increase_actually_used(figs):
    """The axis read "one-log" while the run used a 2-log increase.

    A hardcoded word in an axis label is a claim about the data that nothing
    checks. It now comes from the run's own config.
    """
    source = (REPO_ROOT / "scripts" / "make_figures.py").read_text()
    assert '"Predicted time to a one-log increase (days)"' not in source
    assert 'log_increase' in source


def test_captions_cover_figures_already_on_disk(figs, tmp_path):
    """Regenerating one figure must not delete the other captions.

    A run with --only once rewrote captions.md with a single entry,
    discarding the six it had written minutes earlier.
    """
    source = (REPO_ROOT / "scripts" / "make_figures.py").read_text()
    assert "on_disk" in source
    assert "just_made | on_disk" in source
