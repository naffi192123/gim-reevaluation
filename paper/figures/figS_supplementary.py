"""Supplementary figures S1 (stain handling) and S2 (probe head and input)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from gimfig import style as S  # noqa: E402
from gimfig.data import IMAGENET, NAMES, PATHOLOGY, Results  # noqa: E402

MODELS = PATHOLOGY + IMAGENET
VARIANTS = ["raw", "macenko", "reinhard", "gray"]


def _stain_panel(ax, t, xlabel, title, xlim):
    ys = -np.arange(len(MODELS), dtype=float)
    off = dict(zip(VARIANTS, [0.27, 0.09, -0.09, -0.27]))
    for m, y in zip(MODELS, ys):
        for v in VARIANTS:
            st = S.STAIN[v]
            ax.plot(t.loc[m, v], y + off[v], ls="none", marker=st["marker"], ms=4.0, color=st["color"],
                    mfc=st["color"] if v == "raw" else "white", mew=0.9)
    ax.axhspan(ys[len(PATHOLOGY) - 1] - 0.5, ys[0] + 0.5, color=S.BAND, lw=0, zorder=0)
    ax.set_yticks(ys, [NAMES[m] for m in MODELS])
    ax.set_ylim(ys[-1] - 0.6, ys[0] + 0.6)
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(*xlim)
    ax.set_xlabel(xlabel)
    ax.set_title(title)


def build_s1(res: Results):
    S.apply_style()
    p1 = res.table("t5b_stain_variants_p1_auc").set_index("model")
    p2 = res.table("t5_stain_variants_cross_session_auc").set_index("model")
    fig, (a, b) = plt.subplots(1, 2, figsize=(S.FULL_WIDTH, 2.9), sharey=True, gridspec_kw=dict(wspace=0.08))
    _stain_panel(a, p1, "AUC, internal CV (P1), mean of 5 repeats", "Internal CV is insensitive to stain",
                 (0.975, 1.0015))
    _stain_panel(b, p2, "AUC, mean of both P2 directions", "Normalisation does not improve transfer", (0.82, 1.0))
    b.tick_params(labelleft=False)
    h = [plt.Line2D([], [], ls="none", marker=S.STAIN[v]["marker"], color=S.STAIN[v]["color"],
                    mfc=S.STAIN[v]["color"] if v == "raw" else "white", ms=4.5, label=S.STAIN[v]["label"])
         for v in VARIANTS]
    fig.legend(handles=h, loc="upper center", ncol=4, bbox_to_anchor=(0.55, -0.02))
    S.panel_label(a, "A")
    S.panel_label(b, "B")
    return fig


def build_s2(res: Results):
    S.apply_style()
    t = res.table("t6_heads_inputs").set_index("model").loc[MODELS]
    cols = [("full224", "knn"), ("full224", "linear"), ("tiles20", "knn"), ("tiles20", "linear"),
            ("tiles20", "abmil")]
    collab = ["Whole\nimage\nk-NN", "Whole\nimage\nlinear", "20\ntiles\nk-NN", "20\ntiles\nlinear", "20\ntiles\nABMIL"]
    cmap = LinearSegmentedColormap.from_list("seq", ["#F7F7F7", "#9ECAE1", "#2171B5", "#08306B"])
    fig, axs = plt.subplots(1, 2, figsize=(S.FULL_WIDTH, 2.9), gridspec_kw=dict(wspace=0.06))
    for k, (ax, metric, title) in enumerate(zip(axs, ["P1_auc", "P2_mean_auc"],
                                              ["Internal CV (P1)", "Cross-session, mean of both directions (P2)"])):
        M = np.array([[t.loc[m, f"{metric} {i} {h}"] for (i, h) in cols] for m in MODELS], float)
        vmin, vmax = 0.70, 1.0
        im = ax.imshow(M, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                v = M[i, j]
                ax.text(j, i, f"{v:.3f}", ha="center", va="center", fontsize=S.SIZE_SMALL,
                        color="white" if (v - vmin) / (vmax - vmin) > 0.55 else S.INK)
        ax.set_xticks(range(len(cols)), collab)
        ax.set_yticks(range(len(MODELS)), [NAMES[m] for m in MODELS] if k == 0 else [])
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.axhline(len(PATHOLOGY) - 0.5, color="white", lw=2.5)
        ax.set_title(title)
    cb = fig.colorbar(im, ax=axs, fraction=0.025, pad=0.015)
    cb.set_label("AUC, IM vs control")
    cb.outline.set_visible(False)
    S.panel_label(axs[0], "A")
    S.panel_label(axs[1], "B")
    return fig


if __name__ == "__main__":
    from make_all import cli
    cli(["figS1", "figS2"])
