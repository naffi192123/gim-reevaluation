"""Shared visual style for every GIM manuscript figure.

Edit colours, fonts and sizes here; every figure module imports from this file, so a change
propagates to the whole figure set.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# --------------------------------------------------------------------------- page geometry
MM = 1 / 25.4
FULL_WIDTH = 183 * MM      # double-column width (in)
SINGLE_WIDTH = 89 * MM     # single-column width (in)

# --------------------------------------------------------------------------- typography
FONT_FAMILY = ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"]
SIZE_BASE, SIZE_SMALL, SIZE_TICK = 8, 7, 7   # titles/axis labels, legends/annotations, ticks
SIZE_PANEL = 10                               # bold panel letters

# --------------------------------------------------------------------------- colours (Okabe-Ito based, colour-vision safe)
INK = "#1A1A1A"
INK2 = "#5A5A5A"
GRID = "#E6E6E6"
BAND = "#F2F2F2"

# Evaluation protocols: one colour + one marker each, used identically in every figure.
PROTOCOL = {
    "P1": dict(color="#5A5A5A", marker="o", fill=False, label="Internal CV, pooled (P1)"),
    "P2_2025to2023": dict(color="#0072B2", marker="s", fill=True, label="Cross-session, 2025\u21922023 (P2)"),
    "P2_2023to2025": dict(color="#D55E00", marker="D", fill=True, label="Cross-session, 2023\u21922025 (P2)"),
    "P3": dict(color="#CC79A7", marker="^", fill=True, label="Time-matched subset (P3)"),
    "P4": dict(color="#009E73", marker="o", fill=True, label="External cohort (P4)"),
}
# Diagnostic classes (labels as used in the manuscript).
CLASS = {"control": dict(color="#E69F00", label="Control"),
         "intestinal_metaplasia": dict(color="#6A3D9A", label="IM")}
# Backbone groups: shade within a protocol hue (pathology = full hue, ImageNet = lighter, dashed).
GROUP_LS = {"pathology": "-", "imagenet": "--", "finetuned": ":"}
# Feature-selection protocol (leakage audit): the red is reserved for the leaky protocol.
LEAKY = "#B2182B"
NESTED = "#1A1A1A"
# Stain handling variants.
STAIN = {"raw": dict(color="#1A1A1A", marker="o", label="Raw colour"),
         "macenko": dict(color="#0072B2", marker="s", label="Macenko"),
         "reinhard": dict(color="#E69F00", marker="^", label="Reinhard"),
         "gray": dict(color="#8C8C8C", marker="D", label="Greyscale")}


def lighten(hex_color, amount=0.45):
    """Mix a colour with white (0 = unchanged, 1 = white)."""
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    r, g, b = (round(c + (255 - c) * amount) for c in (r, g, b))
    return f"#{r:02X}{g:02X}{b:02X}"


def apply_style():
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": FONT_FAMILY, "font.size": SIZE_BASE,
        "axes.titlesize": SIZE_BASE, "axes.labelsize": SIZE_BASE, "axes.titleweight": "regular",
        "axes.titlelocation": "left", "axes.titlepad": 4,
        "xtick.labelsize": SIZE_TICK, "ytick.labelsize": SIZE_TICK, "legend.fontsize": SIZE_SMALL,
        "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
        "text.color": INK, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.direction": "out", "ytick.direction": "out",
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False,
        "legend.frameon": False, "legend.handlelength": 1.4, "legend.borderaxespad": 0.2,
        "lines.linewidth": 1.2, "lines.markersize": 4.5,
        "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
        "svg.fonttype": "none",           # text stays editable in Illustrator/Inkscape
        "pdf.fonttype": 42, "ps.fonttype": 42,
    })


def panel_label(ax, letter, dx=0.0, dy=0.0, fig=None):
    """Bold upper-case panel letter left of the y tick labels, level with the top of the panel title."""
    fig = fig or ax.figure
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    inv = fig.transFigure.inverted()
    box = ax.get_window_extent(r).transformed(inv)
    x = box.x0
    ybb = ax.yaxis.get_tightbbox(r)
    if ybb is not None and ax.yaxis.get_visible():
        x = min(x, ybb.transformed(inv).x0)
    top = box.y1
    if ax.get_title(loc="left") or ax.get_title():
        t = ax.title if ax.get_title() else ax._left_title
        top = max(top, t.get_window_extent(r).transformed(inv).y1)
    fig.text(x - 0.008 + dx, top + dy, letter, fontsize=SIZE_PANEL, fontweight="bold",
             ha="right", va="top", color=INK)


def protocol_marker(ax, x, y, key, size=4.5, **kw):
    p = PROTOCOL[key]
    ax.plot(x, y, ls="none", marker=p["marker"], ms=size, mew=0.9, color=p["color"],
            mfc=p["color"] if p["fill"] else "white", mec=p["color"], **kw)


def save(fig, out_dir, name, tiff_dpi=600, png_dpi=800):
    """Write <name>.tiff (600 dpi, LZW), <name>.png (800 dpi) and <name>.svg (editable text)."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    kw = dict(bbox_inches="tight", pad_inches=0.03)
    fig.savefig(out / f"{name}.tiff", dpi=tiff_dpi, pil_kwargs={"compression": "tiff_lzw"}, **kw)
    fig.savefig(out / f"{name}.png", dpi=png_dpi, **kw)
    fig.savefig(out / f"{name}.svg", **kw)
    return [out / f"{name}.{e}" for e in ("tiff", "png", "svg")]
