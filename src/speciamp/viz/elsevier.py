"""Figure style and export for Elsevier journals (Food Control).

Everything here follows Elsevier's published artwork instructions, so the
numbers are theirs and not preferences:

Column widths, in millimetres, which figures are drawn AT rather than scaled
to afterwards. Scaling a figure after the fact changes every font size and
line width in it, which is how a 7 pt label becomes a 4 pt label.

    minimal 30, single 90, one-and-a-half 140, double (full width) 190

Resolution depends on what the figure contains, not on what looks nice:

    halftone (continuous tone)            300 dpi
    combination (line art + halftone)     500 dpi
    line art (graphs and charts)         1000 dpi

A plot of lines, markers and text is line art and wants 1000 dpi. A plot
containing an image, such as a heatmap, is combination art and wants 500.
Passing the wrong kind is the one mistake that cannot be fixed by
resubmitting the same file, so ``save_figure`` takes it explicitly.

Line widths are at or above the recommended 0.25 pt (0.1 pt absolute
minimum). Text is set at around 7 pt at final size, 6 pt for subscripts,
which is why the figure is drawn at its true printed width.

Colour is RGB, as Elsevier prefers, and every series is distinguishable
without colour as well: a reader printing in greyscale, and a colour-blind
reader, both get the same information from line style and marker shape.

Gridlines are off everywhere. Nothing here turns them on.
"""

from __future__ import annotations

import io
import logging
from pathlib import Path
from typing import Literal

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.figure import Figure

log = logging.getLogger(__name__)

__all__ = [
    "COLORS", "DPI", "MARKERS", "WIDTH_MM", "apply_style", "figure",
    "mm_to_in", "resolve_font", "save_figure",
]

WIDTH_MM = {"minimal": 30.0, "single": 90.0, "onehalf": 140.0,
            "double": 190.0}

DPI = {"halftone": 300, "combination": 500, "line": 1000}

ArtworkKind = Literal["halftone", "combination", "line"]

# Arial and Helvetica first, as Elsevier recommends. Liberation Sans is
# metrically identical to Arial and Nimbus Sans to Helvetica, so either is a
# faithful substitute on a machine without the originals; DejaVu is last
# because it is wider and would change the look of every label. resolve_font
# reports what it picked, because a silent fall through to the last entry is
# how figures end up not matching the journal's other articles.
FONT_PREFERENCE = (
    "Arial", "Helvetica", "Liberation Sans", "Nimbus Sans", "Helvetica Neue",
    "FreeSans", "DejaVu Sans",
)
ARIAL_COMPATIBLE = frozenset({"Arial", "Liberation Sans"})
HELVETICA_COMPATIBLE = frozenset({"Helvetica", "Nimbus Sans",
                                  "Helvetica Neue"})

# A print-safe, colour-blind-safe sequence (Okabe-Ito). Readable in greyscale
# because the luminances differ, and never the only cue: pair with MARKERS
# and dash patterns.
COLORS = {
    "black": "#000000",
    "blue": "#0072B2",
    "orange": "#E69F00",
    "green": "#009E73",
    "red": "#D55E00",
    "purple": "#CC79A7",
    "cyan": "#56B4E9",
    "yellow": "#F0E442",
    "grey": "#7F7F7F",
}
MARKERS = ("o", "s", "^", "D", "v", "P", "X", "*")
DASHES = ((), (4, 1.5), (1, 1.2), (5, 1.5, 1, 1.5), (3, 1, 3, 1, 1, 1))


def mm_to_in(mm: float) -> float:
    return mm / 25.4


def resolve_font() -> tuple[str, str]:
    """Pick the best available sans-serif, and say what it means.

    Returns the family name and a one-line note describing how faithful it
    is, so a run on a machine without Arial says so rather than quietly
    producing figures in a different typeface.
    """
    available = {f.name for f in fm.fontManager.ttflist}
    for name in FONT_PREFERENCE:
        if name in available:
            if name in ARIAL_COMPATIBLE:
                note = (f"{name} (metrically identical to Arial)"
                        if name != "Arial" else "Arial, as recommended")
            elif name in HELVETICA_COMPATIBLE:
                note = (f"{name} (metrically identical to Helvetica)"
                        if name != "Helvetica" else
                        "Helvetica, as recommended")
            else:
                note = (f"{name} -- NOT metrically compatible with Arial or "
                        "Helvetica; labels will not match the journal's "
                        "other figures. Install Liberation Sans.")
            return name, note
    return "sans-serif", ("no known sans-serif found; matplotlib's default "
                          "will be used")


def apply_style() -> str:
    """Set the global style. Returns the font note, for logging."""
    family, note = resolve_font()
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": [family, *FONT_PREFERENCE],
        # ~7 pt at final size, 6 pt for the smallest text, per Elsevier.
        "font.size": 7.0,
        "axes.labelsize": 7.0,
        "axes.titlesize": 7.5,
        "xtick.labelsize": 6.5,
        "ytick.labelsize": 6.5,
        "legend.fontsize": 6.5,
        "figure.titlesize": 8.0,

        # No gridlines, anywhere, in any figure this style is applied to.
        "axes.grid": False,
        "axes.grid.which": "major",
        "polaraxes.grid": False,
        "axes3d.grid": False,

        # Only the left and bottom spines, so the data is not boxed in.
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.5,
        "axes.axisbelow": True,

        # At or above the 0.25 pt recommended minimum.
        "lines.linewidth": 0.9,
        "lines.markersize": 3.0,
        "lines.markeredgewidth": 0.5,
        "patch.linewidth": 0.5,
        "hatch.linewidth": 0.5,
        "grid.linewidth": 0.4,

        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.major.width": 0.5,
        "ytick.major.width": 0.5,
        "xtick.minor.width": 0.4,
        "ytick.minor.width": 0.4,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "xtick.minor.size": 1.5,
        "ytick.minor.size": 1.5,

        "legend.frameon": False,
        "legend.handlelength": 2.2,
        "legend.columnspacing": 1.2,
        "legend.borderpad": 0.2,
        "legend.labelspacing": 0.3,

        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "axes.facecolor": "white",
        # NOT "tight". A tight bounding box trims the figure to its ink,
        # so a figure built at 90 mm comes out narrower and the journal
        # scales it back up to the column, multiplying every font size and
        # line width by the same factor. Then 7 pt text is no longer 7 pt.
        # Constrained layout packs the axes inside the exact requested
        # width instead, so what is drawn at 90 mm prints at 90 mm.
        "savefig.bbox": None,
        "savefig.pad_inches": 0.0,
        "figure.constrained_layout.use": True,
        "figure.constrained_layout.h_pad": 0.02,
        "figure.constrained_layout.w_pad": 0.02,
        "figure.constrained_layout.hspace": 0.03,
        "figure.constrained_layout.wspace": 0.03,

        # Keep text as text in the vector outputs, so it can be checked and
        # corrected at proof stage rather than being frozen into curves.
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
    })
    return note


def figure(width: str = "single", height_mm: float | None = None,
           **kwargs) -> Figure:
    """A figure drawn at its true printed size.

    ``width`` names an Elsevier column width. Height defaults to a little
    under the golden ratio of the width, which suits a single panel; pass
    ``height_mm`` for anything else.
    """
    if width not in WIDTH_MM:
        raise ValueError(f"width must be one of {sorted(WIDTH_MM)}")
    w_mm = WIDTH_MM[width]
    h_mm = height_mm if height_mm is not None else w_mm * 0.72
    return plt.figure(figsize=(mm_to_in(w_mm), mm_to_in(h_mm)), **kwargs)


def _write_tiff(fig: Figure, path: Path, dpi: int) -> None:
    """TIFF via PIL, because matplotlib has no TIFF writer.

    LZW is lossless and is what Elsevier asks for to keep file sizes down.
    The dpi is written into the file's metadata as well as being used to
    rasterise, since a TIFF without it leaves the printed size ambiguous.
    """
    from PIL import Image

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi)
    buf.seek(0)
    with Image.open(buf) as im:
        # RGB, as Elsevier prefers; drop any alpha, which TIFF consumers
        # handle inconsistently and which has no meaning in print.
        if im.mode in ("RGBA", "LA", "P"):
            background = Image.new("RGB", im.size, "white")
            background.paste(im, mask=im.convert("RGBA").split()[-1])
            im = background
        else:
            im = im.convert("RGB")
        im.save(path, format="TIFF", compression="tiff_lzw",
                dpi=(float(dpi), float(dpi)))


def save_figure(fig: Figure, stem: str, outdir: Path | str,
                kind: ArtworkKind = "line",
                formats: tuple[str, ...] = ("png", "svg", "pdf", "tiff"),
                close: bool = True) -> dict[str, Path]:
    """Write one figure in every requested format, at the right resolution.

    ``kind`` decides the raster resolution and must describe the CONTENT:
    "line" for a plot of lines, markers and text; "combination" when the
    figure contains an image such as a heatmap; "halftone" for a photograph.
    Getting it wrong produces a file the journal will reject at production
    rather than at submission.
    """
    if kind not in DPI:
        raise ValueError(f"kind must be one of {sorted(DPI)}")
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    dpi = DPI[kind]

    written: dict[str, Path] = {}
    for fmt in formats:
        path = outdir / f"{stem}.{fmt}"
        if fmt == "tiff":
            _write_tiff(fig, path, dpi)
        elif fmt in ("svg", "pdf", "eps"):
            # Vector: resolution does not apply, but any rasterised element
            # inside inherits this, so it is still set.
            fig.savefig(path, format=fmt, dpi=dpi)
        else:
            fig.savefig(path, format=fmt, dpi=dpi)
        written[fmt] = path

    if close:
        plt.close(fig)
    return written


def no_gridlines(*axes) -> None:
    """Belt and braces for axes created by pandas or seaborn.

    Those call into matplotlib with their own defaults and can switch grids
    back on behind the rcParams, so anything drawn by them passes through
    here.
    """
    for ax in axes:
        ax.grid(False)
        ax.set_axisbelow(True)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)


def panel_label(ax, text: str, dx: float = -0.16, dy: float = 1.04) -> None:
    """An (a)/(b) panel label, placed in axes coordinates."""
    ax.text(dx, dy, text, transform=ax.transAxes, fontsize=8.0,
            fontweight="bold", va="top", ha="left")
