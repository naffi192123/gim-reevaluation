"""Figure 2. Acquisition descriptors identify the capture session and predict IM only within pooled data."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from gimfig import style as S  # noqa: E402
from gimfig.data import Results  # noqa: E402

# Descriptor sets as named in t1_shortcut_audit.csv -> display label (feature count kept).
FEATURES = [
    ("All colour/illumination descriptors (156)", "All colour and illumination (156)"),
    ("Colour histograms (RGB+HSV, 96)", "Colour histograms, RGB + HSV (96)"),
    ("Background tiles, ViT-B ImageNet (768)", "Background-only tiles, ViT-B (768)"),
    ("Background glass colour (4)", "Background glass colour (4)"),
    ("Global brightness/contrast/sharpness/tissue (4)", "Brightness, contrast, sharpness, tissue (4)"),
    ("EXIF exposure time (1)", "EXIF exposure time (1)"),
]
PROTOCOLS = ["P1", "P2_2025to2023", "P2_2023to2025"]


def panel_session(ax, d, ys):
    """Capture-year AUC (2023 vs 2025) under P1; background-tile descriptors were not run for this task."""
    for (key, _), y in zip(FEATURES, ys):
        r = d[(d.features == key) & (d.task == "session 2023 vs 2025") & (d.protocol == "P1")]
        if r.empty:
            ax.text(0.505, y, "not run", va="center", fontsize=S.SIZE_SMALL, color=S.INK2, style="italic")
            continue
        r = r.iloc[0]
        ax.plot([r.auc_lo, r.auc_hi], [y, y], color=S.INK2, lw=1.0, solid_capstyle="butt")
        S.protocol_marker(ax, r.auc, y, "P1", size=5)
    ax.axvline(0.5, color=S.INK2, lw=0.6, ls=":")
    ax.set_xlim(0.48, 1.01)
    ax.set_xlabel("AUC, capture year 2023 vs 2025")
    ax.set_title("Descriptors identify the session")


def panel_im(ax, d, ys):
    off = {"P1": 0.24, "P2_2025to2023": 0.0, "P2_2023to2025": -0.24}
    for (key, _), y in zip(FEATURES, ys):
        for p in PROTOCOLS:
            r = d[(d.features == key) & (d.task == "IM vs control") & (d.protocol == p)].iloc[0]
            c = S.PROTOCOL[p]["color"]
            # P1 AUC is the mean of 5 CV repeats; its stored CI comes from repeat 0 only, so none is drawn.
            if p != "P1":
                ax.plot([r.auc_lo, r.auc_hi], [y + off[p]] * 2, color=c, lw=1.0, solid_capstyle="butt")
            S.protocol_marker(ax, r.auc, y + off[p], p, size=4.2)
    ax.axvline(0.5, color=S.INK2, lw=0.6, ls=":")
    ax.set_xlim(0.30, 1.01)
    ax.set_xlabel("AUC, IM vs control (P2: 95% CI)")
    ax.set_title("Their IM signal does not transfer across sessions")
    handles = [plt.Line2D([], [], ls="none", marker=S.PROTOCOL[p]["marker"], color=S.PROTOCOL[p]["color"],
                          mfc=S.PROTOCOL[p]["color"] if S.PROTOCOL[p]["fill"] else "white", ms=4.5,
                          label=S.PROTOCOL[p]["label"]) for p in PROTOCOLS]
    ax.figure.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.55, 0.0), ncol=3,
                     columnspacing=1.2, handletextpad=0.3)


def build(res: Results):
    S.apply_style()
    d = res.table("t1_shortcut_audit")
    ys = np.arange(len(FEATURES))[::-1].astype(float)
    fig, (a, b) = plt.subplots(1, 2, figsize=(S.FULL_WIDTH - 0.6, 2.9), sharey=True,
                               gridspec_kw=dict(width_ratios=[0.75, 1.25], wspace=0.08))
    panel_session(a, d, ys)
    panel_im(b, d, ys)
    a.set_yticks(ys, [lab for _, lab in FEATURES])
    a.tick_params(axis="y", length=0)
    b.tick_params(axis="y", length=0)
    a.set_ylim(-0.55, len(FEATURES) - 0.45)
    for ax in (a, b):
        for y in ys[::2]:
            ax.axhspan(y - 0.5, y + 0.5, color=S.BAND, zorder=0, lw=0)
    S.panel_label(a, "A")
    S.panel_label(b, "B")
    return fig


if __name__ == "__main__":
    from make_all import cli
    cli(["fig2"])
