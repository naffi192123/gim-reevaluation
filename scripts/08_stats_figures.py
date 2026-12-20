"""Paired statistics and summary figures for the benchmark (run after 04_benchmark.py).

Comparisons (main setting: raw colour, 20-tile mean input, linear probe):
  every pathology model vs the best ImageNet model, by DeLong (P1 repeat 0 and each P2 direction) and by the
  Nadeau-Bengio corrected resampled t-test on per-fold AUC (P1, 5 x 10 folds); Holm correction per test family.
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from _common import setup, save_table
from gimre.data import load_metadata
from gimre.evaluation import folds
from gimre.metrics import delong, corrected_ttest, holm

cfg, args = setup(__doc__, {"--variant": dict(default="raw"), "--input": dict(default="tiles20"),
                            "--head": dict(default="linear")})
meta = load_metadata(cfg)
y = meta.label.values
res, fig_dir = cfg.path("results_dir"), cfg.path("results_dir") / "figures"
bench = pd.DataFrame([json.load(open(f)) for f in sorted((cfg.path("cache_dir") / "bench").glob("*.json"))])
main = bench[(bench["variant"] == args.variant) & (bench["input"] == args.input) & (bench["head"] == args.head)]
P2 = ["P2_2025to2023", "P2_2023to2025"]


def preds(model, proto, rep=0, variant=args.variant):
    d = pd.read_csv(res / "predictions" / f"{model}__{variant}__{args.input}__{args.head}.csv.gz")
    d = d[(d.protocol == proto) & (d.rep == rep)]
    return d.set_index("rel").loc[meta.rel[meta.rel.isin(d.rel)]]


imn = main[main.group == "imagenet"].sort_values("P1_auc", ascending=False)
ref = imn.model.iloc[0]
rows = []
for m in main[main.group == "pathology"].model:
    r = {"model": m, "reference": ref}
    a, b = preds(m, "P1"), preds(ref, "P1")
    r["P1_auc"], r["P1_auc_ref"], _, r["P1_delong_p"] = delong(a.label.values, a.prob.values, b.prob.values)
    for p in P2:
        a, b = preds(m, p), preds(ref, p)
        r[f"{p}_auc"], r[f"{p}_auc_ref"], _, r[f"{p}_delong_p"] = delong(a.label.values, a.prob.values, b.prob.values)
    # per-fold AUC differences across all P1 repeats
    diffs = []
    for rep, s in enumerate(cfg["seeds"]):
        a, b, f = preds(m, "P1", rep), preds(ref, "P1", rep), folds(y, cfg["cv_folds"], s)
        for k in range(cfg["cv_folds"]):
            te = f == k
            diffs.append(roc_auc_score(y[te], a.prob.values[te]) - roc_auc_score(y[te], b.prob.values[te]))
    n = len(y)
    r["P1_fold_auc_diff"], (_, r["P1_corrected_t_p"]) = np.mean(diffs), corrected_ttest(diffs, n * 0.9, n * 0.1)
    rows.append(r)
st = pd.DataFrame(rows)
for c in [c for c in st if c.endswith("_p")]:
    st[c + "_holm"] = holm(st[c].values)
save_table(st, cfg, "t4_stats_pathology_vs_imagenet", ".4f")

# Figure: in-distribution vs cross-session AUC
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
cmap = {"imagenet": "#2b6cb0", "pathology": "#c05621"}
for _, r in main.iterrows():
    x2 = np.mean([r[f"{p}_auc"] for p in P2])
    ax[0].scatter(r.P1_auc, x2, c=cmap[r.group]); ax[0].annotate(r.model, (r.P1_auc, x2), fontsize=7)
    ax[1].scatter(r.session_auc_within_class, x2, c=cmap[r.group]); ax[1].annotate(r.model, (r.session_auc_within_class, x2), fontsize=7)
ax[0].set_xlabel("P1 nested CV AUC"); ax[0].set_ylabel("P2 cross-session AUC (mean of both directions)")
ax[1].set_xlabel("capture-session decodability within class (AUC)")
for a in ax:
    a.grid(alpha=.3)
ax[0].plot([.5, 1], [.5, 1], "k--", lw=.7)
p2m = main[[f"{p}_auc" for p in P2]].mean(1)
ax[0].set_xlim(main.P1_auc.min() - .004, 1.0015); ax[0].set_ylim(p2m.min() - .02, 1.0)
ax[0].legend(handles=[plt.Line2D([], [], ls="", marker="o", c=c, label=g) for g, c in cmap.items()], fontsize=8)
plt.tight_layout(); plt.savefig(fig_dir / "f3_benchmark_p1_vs_p2.png", dpi=200); plt.close()

# Figure: stain variant effect on cross-session AUC
v = bench[(bench["input"] == args.input) & (bench["head"] == args.head)].copy()
v["P2_mean_auc"] = v[[f"{p}_auc" for p in P2]].mean(1)
pv = v.pivot_table(index="model", columns="variant", values="P2_mean_auc")
pv = pv.reindex(columns=[c for c in cfg["stain_variants"] if c in pv])
save_table(pv.reset_index(), cfg, "t5_stain_variants_cross_session_auc", ".3f")
pv1 = v.pivot_table(index="model", columns="variant", values="P1_auc").reindex(columns=pv.columns)
save_table(pv1.reset_index(), cfg, "t5b_stain_variants_p1_auc", ".3f")
ax = pv.plot.bar(figsize=(9, 3.5), rot=30)
ax.axhline(.5, c="k", lw=.7, ls="--"); ax.set_ylabel("P2 cross-session AUC"); ax.set_ylim(.4, 1)
plt.tight_layout(); plt.savefig(fig_dir / "f4_stain_variants.png", dpi=200); plt.close()

# Head / input comparison table
hv = bench[bench["variant"] == args.variant].copy()
hv["P2_mean_auc"] = hv[[f"{p}_auc" for p in P2]].mean(1)
save_table(hv.pivot_table(index="model", columns=["input", "head"], values=["P1_auc", "P2_mean_auc"]).round(3)
           .reset_index().pipe(lambda d: d.set_axis([" ".join(map(str, c)).strip() for c in d.columns], axis=1)),
           cfg, "t6_heads_inputs", ".3f")

# Figure: external validation (if 07_external_validation.py has been run)
ext = {v: res / "tables" / f"t7_external_validation_{v}.csv" for v in ("raw", "macenko")}
ext = {v: pd.read_csv(p) for v, p in ext.items() if p.exists()}
if ext:
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    order = cfg["imagenet_models"] + cfg["pathology_models"]
    for j, (v, d) in enumerate(ext.items()):
        d = d[d.cohort == "all"].set_index("model").reindex([m for m in order if m in set(d.model)])
        x = np.arange(len(d))
        ax[0].bar(x + j * .4 - .2, d.auc, .4, label=f"{v}: patch AUC")
        ax[0].scatter(x + j * .4 - .2, d.patient_auc, c="k", s=12, zorder=3, label="patient AUC" if j == 0 else None)
        ax[0].set_xticks(x); ax[0].set_xticklabels(d.index, rotation=30, fontsize=8)
        if v == "raw" or len(ext) == 1:
            fr = [0, 1, 5, 10]
            for m, r in d.iterrows():
                ax[1].plot(fr, [r.auc, r.auc_adapt_1pct, r.auc_adapt_5pct, r.auc_adapt_10pct], marker="o",
                           ls="-" if m in cfg["pathology_models"] else "--", label=m)
            ax[1].set_title(f"label-efficient adaptation ({v})", fontsize=9)
    ax[0].axhline(.5, c="k", lw=.7, ls="--"); ax[0].set_ylim(.4, 1); ax[0].set_ylabel("external AUC (Colombian cohort)")
    ax[0].legend(fontsize=7)
    ax[1].set_xlabel("% external labels added"); ax[1].set_ylabel("external AUC"); ax[1].legend(fontsize=6, ncol=2)
    ax[1].grid(alpha=.3)
    plt.tight_layout(); plt.savefig(fig_dir / "f5_external_validation.png", dpi=200); plt.close()
print("done")
