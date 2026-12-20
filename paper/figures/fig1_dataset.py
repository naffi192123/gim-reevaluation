"""Figure 1. Capture-session confound in the internal dataset and the four evaluation protocols."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

from gimfig import style as S  # noqa: E402
from gimfig.data import Results  # noqa: E402


def panel_timeline(axes, meta):
    """One small axis per capture day; x = clock time, rows = class, one tick per image."""
    days = sorted(meta.session_date.unique())
    for ax, day in zip(axes, days):
        d = meta[meta.session_date == day]
        for row, cls in enumerate(["intestinal_metaplasia", "control"]):
            t = d[d.cls == cls].datetime
            if len(t) == 0:
                ax.text(13.25, row, "none", va="center", ha="left", fontsize=S.SIZE_SMALL, color=S.INK2)
                continue
            h = t.dt.hour + t.dt.minute / 60 + t.dt.second / 3600
            ax.vlines(h, row - 0.32, row + 0.32, color=S.CLASS[cls]["color"], lw=0.35, alpha=0.9)
        ax.set_ylim(-0.6, 1.6)
        ax.set_yticks([0, 1], ["IM", "Control"])
        ax.set_xlim(13, 19.5)
        ax.set_xticks(range(13, 20))
        ax.set_title(f"{day}  (n = {len(d):,})", fontsize=S.SIZE_SMALL, color=S.INK2, pad=2)
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)
    for ax in axes[:-1]:
        ax.tick_params(labelbottom=False)
    axes[-1].set_xticklabels([f"{h}:00" for h in range(13, 20)])
    axes[-1].set_xlabel("Capture time (EXIF, local clock)")


def panel_counts(ax, counts):
    """Images per capture day and class (t0_sessions_by_class)."""
    days = list(counts.session_date)
    y = np.arange(len(days))[::-1]
    h = 0.36
    for off, cls in [(h / 2, "control"), (-h / 2, "intestinal_metaplasia")]:
        v = counts[cls].values
        ax.barh(y + off, v, height=h, color=S.CLASS[cls]["color"], label=S.CLASS[cls]["label"])
        for yi, vi in zip(y + off, v):
            ax.text(vi + 8, yi, f"{vi}", va="center", fontsize=S.SIZE_SMALL, color=S.INK)
    ax.set_yticks(y, days)
    ax.set_xlabel("Images")
    ax.set_xlim(0, counts[["control", "intestinal_metaplasia"]].values.max() * 1.18)
    ax.tick_params(axis="y", length=0)
    ax.legend(loc="center right", handlelength=1.0)


def panel_protocols(ax, counts, tm, ext):
    """Schematic of the evaluation protocols; every n is read from the result tables."""
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    n_all = int(counts[["control", "intestinal_metaplasia"]].values.sum())
    n23 = int(counts[counts.session_date.str.startswith("2023")][["control", "intestinal_metaplasia"]].values.sum())
    n25 = n_all - n23
    tmn = dict(zip(tm.cls, tm.n))
    ea = ext[ext.cohort == "all"].iloc[0]
    rows = [
        ("P1", "Internal CV, pooled",
         f"Nested 10-fold CV \u00d7 5 repeats on all {n_all:,} images (both sessions mixed)", "internal"),
        ("P2_2025to2023", "Cross-session",
         f"Train on 2025 (n = {n25}) \u2192 test on 2023 (n = {n23})", "held-out session"),
        ("P2_2023to2025", "Cross-session",
         f"Train on 2023 (n = {n23}) \u2192 test on 2025 (n = {n25})", "held-out session"),
        ("P3", "Time-matched subset",
         f"Overlap window on 3 May 2025: {tmn['control']} control, {tmn['intestinal_metaplasia']} IM (CV, 5 repeats)",
         "internal"),
        ("P4", "External cohort (Colombia)",
         f"Train on all {n_all:,} internal images \u2192 test on {int(ea.n):,} patches, "
         f"2 hospitals, {int(ea.n_patients)} patient groups", "independent test"),
    ]
    yy = np.linspace(0.9, 0.1, len(rows))
    for (key, name, desc, kind), y in zip(rows, yy):
        p = S.PROTOCOL[key]
        ax.add_patch(FancyBboxPatch((0.005, y - 0.075), 0.99, 0.15, boxstyle="round,pad=0,rounding_size=0.02",
                                    fc=S.lighten(p["color"], 0.88), ec=p["color"], lw=0.7,
                                    ls="--" if kind == "internal" else "-"))
        S.protocol_marker(ax, 0.035, y, key, size=5.5)
        tag = "P2" if key.startswith("P2") else key
        ax.text(0.065, y + 0.025, f"{tag}  {name}", fontsize=S.SIZE_BASE, fontweight="bold", va="center",
                color=S.INK)
        ax.text(0.065, y - 0.035, desc, fontsize=S.SIZE_SMALL, va="center", color=S.INK)
        ax.text(0.985, y + 0.025, kind, fontsize=S.SIZE_SMALL, va="center", ha="right", color=S.INK2,
                style="italic")


def build(res: Results):
    S.apply_style()
    meta = res.metadata()
    counts = res.table("t0_sessions_by_class")
    tm = res.table("t0_time_matched_subset")
    ext = res.table("t7_external_validation_raw")

    fig = plt.figure(figsize=(S.FULL_WIDTH, 5.0))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.55, 1], height_ratios=[1, 1.05], hspace=0.42, wspace=0.32)
    gA = gs[0, 0].subgridspec(3, 1, hspace=0.55)
    axA = [fig.add_subplot(gA[i]) for i in range(3)]
    axB = fig.add_subplot(gs[0, 1])
    axC = fig.add_subplot(gs[1, :])
    panel_timeline(axA, meta)
    panel_counts(axB, counts)
    panel_protocols(axC, counts, tm, ext)
    S.panel_label(axA[0], "A")
    S.panel_label(axB, "B")
    S.panel_label(axC, "C", dx=0.02)
    return fig


if __name__ == "__main__":
    from make_all import cli
    cli(["fig1"])
