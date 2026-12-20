"""Figure 3. Feature selection outside cross-validation inflates accuracy; the published pipeline does not
transfer across capture sessions."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from gimfig import style as S  # noqa: E402
from gimfig.data import Results  # noqa: E402

SELECTORS = ["LASSO", "INCA", "mRMR", "ReliefF", "ANOVA F", "Chi-square"]


def fmt_p(p):
    return "p < 0.001" if p < 0.001 else f"p = {p:.2f}" if p >= 0.01 else f"p = {p:.3f}"


def panel_leak(ax, d):
    none = d[d.selector.str.startswith("None")].iloc[0]
    ys = np.arange(len(SELECTORS))[::-1]
    for s, y in zip(SELECTORS, ys):
        leak = d[(d.selector == s) & d.protocol.str.contains("outside")].iloc[0]
        nest = d[(d.selector == s) & d.protocol.str.contains("nested")].iloc[0]
        a, n = leak.acc * 100, nest.acc * 100
        ax.plot([n, a], [y, y], color="#BDBDBD", lw=2.2, zorder=1, solid_capstyle="butt")
        ax.errorbar(n, y, xerr=nest.acc_sd * 100, fmt="o", ms=4.8, color=S.NESTED, mfc=S.NESTED, mec="white",
                    mew=0.6, elinewidth=0.8, capsize=0, zorder=3)
        ax.errorbar(a, y, xerr=leak.acc_sd * 100, fmt="o", ms=4.8, color=S.LEAKY, mfc="white", mec=S.LEAKY,
                    mew=1.1, elinewidth=0.8, capsize=0, zorder=3)
        ax.text(100.8, y, f"+{(a - n):.1f} pp, {fmt_p(nest.p_corrected_t)}", va="center",
                fontsize=S.SIZE_SMALL, color=S.INK)
    ax.axvline(none.acc * 100, color=S.INK2, lw=0.7, ls="--", zorder=0)
    ax.text(none.acc * 100, len(SELECTORS) - 0.35, f"no selection, {none.acc * 100:.1f}%", ha="center",
            va="bottom", fontsize=S.SIZE_SMALL, color=S.INK2)
    ax.set_yticks(ys, SELECTORS)
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(-0.6, len(SELECTORS) + 0.1)
    ax.set_xlim(86.5, 108.5)
    ax.spines["bottom"].set_bounds(86.5, 100.5)
    ax.set_xticks([88, 90, 92, 94, 96, 98, 100])
    ax.set_xlabel("10-fold CV accuracy (%), mean \u00b1 SD over repeats")
    ax.set_title("Selection before CV inflates accuracy")
    h = [plt.Line2D([], [], ls="none", marker="o", color=S.LEAKY, mfc="white", ms=5, mew=1.1,
                    label="Selection on all images (published protocol)"),
         plt.Line2D([], [], ls="none", marker="o", color=S.NESTED, ms=5, label="Selection inside each training fold")]
    ax.legend(handles=h, loc="upper left", bbox_to_anchor=(0.0, -0.2), ncol=1)


def panel_transfer(ax, d2, d2b):
    """ViSwNeXtNet pipeline: P1 AUC (t2_leakage_audit) vs cross-session AUC (t2b, no CI available)."""
    none = d2[d2.selector.str.startswith("None")].iloc[0]
    inca = d2[(d2.selector == "INCA") & d2.protocol.str.contains("nested")].iloc[0]
    rows = [("QSVM, all features", "All features\n+ QSVM", none.auc),
            ("INCA + QSVM (ViSwNeXtNet)", "INCA + QSVM\n(ViSwNeXtNet)", inca.auc)]
    xs = np.arange(3)
    for i, (key, lab, p1) in enumerate(rows):
        off = (i - 0.5) * 0.28
        vals = [p1]
        for tr, te in [(2025, 2023), (2023, 2025)]:
            vals.append(d2b[(d2b.pipeline == key) & (d2b.train == tr) & (d2b.test == te)].auc.iloc[0])
        ls = "-" if i == 0 else "--"
        ax.plot(xs + off, vals, color="#9E9E9E", lw=0.8, ls=ls, zorder=1)
        for x, v, p in zip(xs + off, vals, ["P1", "P2_2025to2023", "P2_2023to2025"]):
            S.protocol_marker(ax, x, v, p, size=5, zorder=3)
    ax.set_xticks(xs, ["Internal CV\n(P1)", "2025\u21922023\n(P2)", "2023\u21922025\n(P2)"])
    ax.set_xlim(-0.4, 2.4)
    h = [plt.Line2D([], [], color="#9E9E9E", ls="-", lw=0.8, label="All features + QSVM"),
         plt.Line2D([], [], color="#9E9E9E", ls="--", lw=0.8, label="INCA + QSVM (ViSwNeXtNet)")]
    ax.legend(handles=h, loc="upper left", bbox_to_anchor=(0.0, -0.25), handlelength=2.2)
    ax.set_ylim(0.68, 1.01)
    ax.set_ylabel("AUC, IM vs control")
    ax.set_title("ViSwNeXtNet-style pipeline across sessions")


def build(res: Results):
    S.apply_style()
    d2 = res.table("t2_leakage_audit")
    d2b = res.table("t2b_viswnextnet_cross_session")
    fig, (a, b) = plt.subplots(1, 2, figsize=(S.FULL_WIDTH + 0.5, 2.85),
                               gridspec_kw=dict(width_ratios=[1.3, 1], wspace=0.3))
    panel_leak(a, d2)
    panel_transfer(b, d2, d2b)
    S.panel_label(a, "A")
    S.panel_label(b, "B")
    return fig


if __name__ == "__main__":
    from make_all import cli
    cli(["fig3"])
