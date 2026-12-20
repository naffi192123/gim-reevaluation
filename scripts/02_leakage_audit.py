"""Experiment 1: leakage audit of feature selection (ViSwNeXtNet pipeline).

Patch-wise ImageNet features (ViT-B + ConvNeXt-T + Swin-T, 16 patches each = 36,864 features) feed a
feature selector and a quadratic SVM. Each selector is run
  outside CV: selected once on all 1,037 images, then 10-fold CV of the SVM (as published), and
  inside CV:  re-selected on every training fold (nested, leak-free).
The paper pipeline (INCA + QSVM) is also tested across capture sessions (P2).
"""
import json
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from _common import setup, save_table
from gimre.data import load_metadata
from gimre.evaluation import QuadraticSVM, folds
from gimre.extract import feature_path, load_features
from gimre.metrics import metrics, summarise, corrected_ttest
from gimre.selection import SELECTORS

cfg, args = setup(__doc__, {"--selectors": dict(nargs="*", default=None)})
meta = load_metadata(cfg)
y = meta.label.values
L = cfg["leakage"]
IMN = cfg["imagenet_models"]

missing = [m for m in IMN if not feature_path(cfg, m, "raw").exists()]
if missing:
    raise SystemExit(f"no raw features for {missing}; run scripts/03_extract_features.py first")
X = np.concatenate([load_features(cfg, m, "raw")["patch16"] for m in IMN], 1)
print(f"features {X.shape}", flush=True)

seeds, nfold = cfg["seeds"], cfg["cv_folds"]
svm = QuadraticSVM()


def kw(name):
    return dict(L["inca"]) if name == "INCA" else {"k": L["k_features"]}


def cv(Xs, seed, select=None, name=None):
    p, ks, f = np.empty(len(y)), [], folds(y, nfold, seed)
    for k in range(nfold):
        tr, te = f != k, f == k
        cols = slice(None)
        if select is not None:
            cols = select(X[tr], y[tr], seed=seed, **kw(name)); ks.append(len(cols))
        p[te] = svm.fit_predict(Xs[tr][:, cols], y[tr], Xs[te][:, cols])
    return p, ks


def fold_acc(p, seed):
    f = folds(y, nfold, seed)
    return np.array([((p[f == k] >= .5) == y[f == k]).mean() for k in range(nfold)])


rows = []
t0 = time.time()
ck = cfg.path("cache_dir") / "leakage"; ck.mkdir(exist_ok=True)   # per-selector checkpoints (resumable)
if (ck / "none.json").exists():
    rows += json.load(open(ck / "none.json"))
else:
    base = [cv(X, s)[0] for s in seeds]
    r = [{"selector": "None (all 36,864)", "protocol": "10-fold CV", "n_features": X.shape[1], **summarise(y, base, 0)}]
    json.dump(r, open(ck / "none.json", "w"), default=float); rows += r

for name in (args.selectors or list(SELECTORS)):
    if (ck / f"{name}.json").exists():
        rows += json.load(open(ck / f"{name}.json")); continue
    sel = SELECTORS[name]
    idx = sel(X, y, seed=0, **kw(name))                       # outside CV (leaky)
    out = [svm_p for svm_p, _ in (cv(X[:, idx], s) for s in seeds)]
    nested_seeds = L["nested_inca_seeds"] if name == "INCA" else seeds[:3]
    ins, ks = [], []
    for s in nested_seeds:
        p, k = cv(X, s, select=sel, name=name); ins.append(p); ks += k
    so, si = summarise(y, out, 0), summarise(y, ins, 0)
    # paired corrected t-test on per-fold accuracy (seeds run both ways)
    d = np.concatenate([fold_acc(out[seeds.index(s)], s) - fold_acc(ins[j], s) for j, s in enumerate(nested_seeds)])
    t, pval = corrected_ttest(d, len(y) * (nfold - 1) / nfold, len(y) / nfold)
    r = [{"selector": name, "protocol": "selection outside CV (published)", "n_features": len(idx), **so},
         {"selector": name, "protocol": "selection inside CV (nested)", "n_features": float(np.mean(ks)),
          **si, "gap_acc": so["acc"] - si["acc"], "gap_auc": so["auc"] - si["auc"], "p_corrected_t": pval}]
    json.dump(r, open(ck / f"{name}.json", "w"), default=float); rows += r
    print(f"{name}: outside {so['acc']:.4f}  inside {si['acc']:.4f}  [{time.time() - t0:.0f}s]", flush=True)

df = pd.DataFrame(rows)
cols = ["selector", "protocol", "n_features", "acc", "acc_sd", "auc", "auc_sd", "bacc", "f1", "gap_acc", "gap_auc",
        "p_corrected_t"]
save_table(df[[c for c in cols if c in df]], cfg, "t2_leakage_audit", ".4f")

# Paper pipeline across capture sessions (selection on the training session only, i.e. leak-free)
sess = meta.session.values
rows2 = []
for tr, te in (("2025", "2023"), ("2023", "2025")):
    a, b = sess == tr, sess == te
    p_all = svm.fit_predict(X[a], y[a], X[b])
    idx = SELECTORS["INCA"](X[a], y[a], seed=0, **kw("INCA"))
    p_inca = svm.fit_predict(X[a][:, idx], y[a], X[b][:, idx])
    for nm, p in (("QSVM, all features", p_all), ("INCA + QSVM (ViSwNeXtNet)", p_inca)):
        rows2.append({"pipeline": nm, "train": tr, "test": te, "n_test": int(b.sum()), **metrics(y[b], p)})
save_table(pd.DataFrame(rows2), cfg, "t2b_viswnextnet_cross_session", ".4f")

# Figure: published vs nested accuracy per selector
d = df[df.selector != "None (all 36,864)"]
names = list(dict.fromkeys(d.selector))
o = [d[(d.selector == n) & d.protocol.str.startswith("selection outside")].acc.item() * 100 for n in names]
i = [d[(d.selector == n) & d.protocol.str.startswith("selection inside")].acc.item() * 100 for n in names]
fig, ax = plt.subplots(figsize=(6, 3.2))
for k, n in enumerate(names):
    ax.plot([i[k], o[k]], [k, k], c="grey", lw=2, zorder=1)
ax.scatter(o, range(len(names)), c="#c05621", label="selection outside CV (published protocol)", zorder=2)
ax.scatter(i, range(len(names)), c="#2b6cb0", label="selection inside CV (nested)", zorder=2)
ax.axvline(df.iloc[0].acc * 100, c="k", ls="--", lw=0.8, label="no selection")
ax.set_yticks(range(len(names))); ax.set_yticklabels(names); ax.set_xlabel("10-fold CV accuracy (%)")
ax.legend(fontsize=7, loc="lower left"); plt.tight_layout()
plt.savefig(cfg.path("results_dir") / "figures" / "f2_leakage_audit.png", dpi=200)
print("done", time.time() - t0)
