"""Figure 4. Benchmark: near-ceiling internal CV hides large differences across capture sessions.

P1 (internal CV) is drawn in its own panel with its own encoding: mean AUC over the 5 CV repeats (open
circle) with every repeat's AUC (small dots). No bootstrap CI is drawn for P1, because the stored P1 CI
was computed from repeat 0 only and does not belong to the 5-repeat mean (see Table3_P1_consistent.csv).
P2 points are single held-out-session estimates with stratified bootstrap 95% CIs.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.metrics import roc_curve  # noqa: E402

from gimfig import style as S  # noqa: E402
from gimfig.data import FINETUNED, IMAGENET, NAMES, PATHOLOGY, Results, check_close, group_of  # noqa: E402

MODELS = PATHOLOGY + IMAGENET + FINETUNED


def _rows():
    ys, y = [], 0.0
    for i, m in enumerate(MODELS):
        if i in (len(PATHOLOGY), len(PATHOLOGY) + len(IMAGENET)):
            y += 0.6                       # gap between model groups
        ys.append(y)
        y += 1
    return -np.array(ys)


def _bands(ax, ys):
    starts = [0, len(PATHOLOGY), len(PATHOLOGY) + len(IMAGENET)]
    ends = [len(PATHOLOGY), len(PATHOLOGY) + len(IMAGENET), len(MODELS)]
    for k, (s, e) in enumerate(zip(starts, ends)):
        if k % 2 == 0:
            ax.axhspan(ys[e - 1] - 0.5, ys[s] + 0.5, color=S.BAND, lw=0, zorder=0)


def panel_p1(ax, res, rows, ys):
    for m, y in zip(MODELS, ys):
        if m in FINETUNED:   # single fine-tuning run: one AUC, no repeat spread
            S.protocol_marker(ax, rows[m]["P1_auc"], y, "P1", size=5, zorder=3)
            ax.text(rows[m]["P1_auc"] - 0.0012, y, "1 run", ha="right", va="center", fontsize=S.SIZE_SMALL,
                    color=S.INK2)
            continue
        reps = res.p1_repeat_aucs(m)
        check_close(reps.mean(), rows[m]["P1_auc"], f"{m} P1 mean AUC")
        ax.plot([reps.min(), reps.max()], [y, y], color=S.PROTOCOL["P1"]["color"], lw=0.9)
        ax.plot(reps.values, np.full(len(reps), y), ls="none", marker="|", ms=4.5, mew=0.8,
                color=S.PROTOCOL["P1"]["color"])
        S.protocol_marker(ax, reps.mean(), y, "P1", size=5, zorder=3)
    ax.set_xlim(0.975, 1.0015)
    ax.set_xticks([0.98, 0.99, 1.00])
    ax.set_xlabel("AUC, internal CV (P1)")
    ax.set_title("Internal CV (P1)")


def panel_p2(ax, rows, ys):
    off = {"P2_2025to2023": 0.17, "P2_2023to2025": -0.17}
    for m, y in zip(MODELS, ys):
        for p in off:
            r = rows[m]
            c = S.PROTOCOL[p]["color"]
            ax.plot([r[f"{p}_auc_lo"], r[f"{p}_auc_hi"]], [y + off[p]] * 2, color=c, lw=1.0)
            S.protocol_marker(ax, r[f"{p}_auc"], y + off[p], p, size=4.3, zorder=3)
    ax.set_xlim(0.64, 1.005)
    ax.set_xlabel("AUC, held-out capture session (95% CI)")
    ax.set_title("Held-out capture session (P2)")
    h = [plt.Line2D([], [], ls="none", marker=S.PROTOCOL[p]["marker"], color=S.PROTOCOL[p]["color"], ms=4.5,
                    label=S.PROTOCOL[p]["label"].replace(" (P2)", "")) for p in off]
    ax.legend(handles=h, loc="upper left", bbox_to_anchor=(-0.02, -0.17), ncol=1)


def panel_roc(ax, res, rows):
    key = "P2_2023to2025"
    hue = S.PROTOCOL[key]["color"]
    shade = {"pathology": hue, "imagenet": S.lighten(hue, 0.5), "finetuned": "#7A7A7A"}
    ax.plot([0, 1], [0, 1], color=S.INK2, lw=0.6, ls=":")
    order = sorted([m for m in MODELS if m != "cnxtgem_colouraug"], key=lambda m: -rows[m][f"{key}_auc"])
    for m in order:
        p = res.predictions(m)
        p = p[p.protocol == key]
        fpr, tpr, _ = roc_curve(p.label, p.prob)
        g = group_of(m)
        ax.plot(fpr, tpr, color=shade[g], ls=S.GROUP_LS[g], lw=0.9 if g != "finetuned" else 1.1)
    ax.set_xlim(-0.01, 1.01)
    ax.set_ylim(-0.01, 1.01)
    ax.set_aspect("equal")
    ax.set_xlabel("1 \u2212 specificity")
    ax.set_ylabel("Sensitivity")
    ax.set_title("ROC, train 2023 \u2192 test 2025")
    h = [plt.Line2D([], [], color=shade["pathology"], ls="-", label="Pathology FMs (5)"),
         plt.Line2D([], [], color=shade["imagenet"], ls="--", label="ImageNet backbones (3)"),
         plt.Line2D([], [], color=shade["finetuned"], ls=":", lw=1.1, label="CNXTGeM-style, fine-tuned")]
    ax.legend(handles=h, loc="upper left", bbox_to_anchor=(-0.05, -0.3), handlelength=2.0)


def build(res: Results):
    S.apply_style()
    rows = res.benchmark()
    ys = _rows()
    fig = plt.figure(figsize=(S.FULL_WIDTH, 3.3))
    gs = fig.add_gridspec(1, 3, width_ratios=[0.62, 1.0, 0.9], wspace=0.08)
    a = fig.add_subplot(gs[0])
    b = fig.add_subplot(gs[1], sharey=a)
    c_spec = gs[2].subgridspec(1, 2, width_ratios=[0.22, 1])
    c = fig.add_subplot(c_spec[1])
    panel_p1(a, res, rows, ys)
    panel_p2(b, rows, ys)
    panel_roc(c, res, rows)
    a.set_yticks(ys, [NAMES[m] for m in MODELS])
    a.set_ylim(ys[-1] - 0.6, ys[0] + 0.6)
    for ax in (a, b):
        _bands(ax, ys)
        ax.tick_params(axis="y", length=0)
    b.tick_params(labelleft=False)
    # group labels inside panel B, top-right of each shaded group
    for name, idx in [("Pathology FMs", PATHOLOGY), ("ImageNet, frozen", IMAGENET),
                      ("ImageNet, fine-tuned", FINETUNED)]:
        y0 = ys[MODELS.index(idx[0])]
        b.text(0.648, y0 + 0.08, name, fontsize=S.SIZE_SMALL, color=S.INK2, style="italic", va="center")
    S.panel_label(a, "A")
    S.panel_label(b, "B")
    S.panel_label(c, "C")
    return fig


if __name__ == "__main__":
    from make_all import cli
    cli(["fig4"])
