"""Figure 5. Independent external validation (P4) on the Colombian cohort."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from gimfig import style as S  # noqa: E402
from gimfig.data import NAMES, PATHOLOGY, Results  # noqa: E402

GREEN = S.PROTOCOL["P4"]["color"]


def panel_auc(ax, e, order, ys):
    for m, y in zip(order, ys):
        r = e.loc[m]
        ax.plot([r.auc_lo, r.auc_hi], [y + 0.15] * 2, color=GREEN, lw=1.0)
        ax.plot(r.auc, y + 0.15, "o", ms=4.8, color=GREEN, mec=GREEN)
        ax.plot(r.patient_auc, y - 0.15, "s", ms=4.3, color=GREEN, mfc="white", mew=1.0)
    ax.axvline(0.5, color=S.INK2, lw=0.6, ls=":")
    ax.set_xlim(0.45, 1.0)
    ax.set_yticks(ys, [NAMES[m] for m in order])
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("External AUC, IM vs control")
    ax.set_title("Internal training only")
    h = [plt.Line2D([], [], ls="none", marker="o", color=GREEN, ms=4.8, label="Patch level (95% CI)"),
         plt.Line2D([], [], ls="none", marker="s", color=GREEN, mfc="white", ms=4.3, label="Patient level")]
    ax.legend(handles=h, loc="upper left", bbox_to_anchor=(-0.05, -0.2))
    n_path = sum(m in PATHOLOGY for m in order)
    ax.axhspan(ys[n_path - 1] - 0.5, ys[0] + 0.5, color=S.BAND, lw=0, zorder=0)


def panel_adapt(ax, e, order):
    x = [0, 1, 5, 10]
    light = S.lighten(GREEN, 0.5)
    for m in order:
        r = e.loc[m]
        yv = [r.auc, r.auc_adapt_1pct, r.auc_adapt_5pct, r.auc_adapt_10pct]
        path = m in PATHOLOGY
        ax.plot(x, yv, ls="-" if path else "--", color=GREEN if path else light, lw=1.0,
                marker="o" if path else "s", ms=3.2, mfc=GREEN if path else "white", mec=GREEN if path else light,
                mew=0.8)
    best = max(order, key=lambda m: e.loc[m].auc_adapt_10pct)
    worst = min(order, key=lambda m: e.loc[m].auc_adapt_10pct)
    for m in (best, worst):
        ax.text(10.6, e.loc[m].auc_adapt_10pct, NAMES[m], va="center", fontsize=S.SIZE_SMALL, color=S.INK)
    ax.set_xticks(x)
    ax.set_xlim(-0.6, 15.5)
    ax.spines["bottom"].set_bounds(0, 10)
    ax.set_ylim(0.58, 1.0)
    ax.set_xlabel("External patches in training (%)")
    ax.set_ylabel("External patch AUC")
    ax.set_title("Adding local labels")
    h = [plt.Line2D([], [], color=GREEN, ls="-", marker="o", ms=3.2, label="Pathology FMs"),
         plt.Line2D([], [], color=light, ls="--", marker="s", mfc="white", ms=3.2, label="ImageNet backbones")]
    ax.legend(handles=h, loc="upper left", bbox_to_anchor=(-0.05, -0.2))


def panel_macenko(ax, e, em, order, ys):
    for m, y in zip(order, ys):
        a, b = e.loc[m], em.loc[m]
        ax.plot([a.auc, b.auc], [y, y], color="#C8C8C8", lw=2.0, zorder=1, solid_capstyle="butt")
        ax.plot(a.auc, y, "o", ms=4.8, color=GREEN, zorder=3)
        ax.plot(b.auc, y, "s", ms=4.3, color=S.STAIN["macenko"]["color"], mfc="white", mew=1.0, zorder=3)
    ax.set_xlim(0.45, 1.0)
    ax.axvline(0.5, color=S.INK2, lw=0.6, ls=":")
    ax.set_yticks(ys, [NAMES[m] for m in order])
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("External patch AUC")
    ax.set_title("Macenko does not help")
    h = [plt.Line2D([], [], ls="none", marker="o", color=GREEN, ms=4.8, label="Raw colour"),
         plt.Line2D([], [], ls="none", marker="s", color=S.STAIN["macenko"]["color"], mfc="white", ms=4.3,
                    label="Macenko-normalised")]
    ax.legend(handles=h, loc="upper left", bbox_to_anchor=(-0.05, -0.2))
    n_path = sum(m in PATHOLOGY for m in order)
    ax.axhspan(ys[n_path - 1] - 0.5, ys[0] + 0.5, color=S.BAND, lw=0, zorder=0)


def build(res: Results):
    S.apply_style()
    e = res.table("t7_external_validation_raw")
    e = e[e.cohort == "all"].set_index("model")
    em = res.table("t7_external_validation_macenko")
    em = em[em.cohort == "all"].set_index("model")
    # pathology models first, each group sorted by raw patch AUC
    order = (sorted([m for m in e.index if m in PATHOLOGY], key=lambda m: -e.loc[m].auc)
             + sorted([m for m in e.index if m not in PATHOLOGY], key=lambda m: -e.loc[m].auc))
    ys = -np.arange(len(order), dtype=float)
    fig = plt.figure(figsize=(S.FULL_WIDTH + 0.5, 2.75))
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1.05, 1], wspace=0.55)
    a, b, c = (fig.add_subplot(gs[i]) for i in range(3))
    panel_auc(a, e, order, ys)
    panel_adapt(b, e, order)
    panel_macenko(c, e, em, order, ys)
    for ax in (a, c):
        ax.set_ylim(ys[-1] - 0.6, ys[0] + 0.6)
    S.panel_label(a, "A")
    S.panel_label(b, "B")
    S.panel_label(c, "C")
    return fig


if __name__ == "__main__":
    from make_all import cli
    cli(["fig5"])
