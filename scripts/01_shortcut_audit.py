"""Experiment 0b: shortcut audit. Can IM vs control be predicted from acquisition cues alone
(colour histograms, illumination, background glass, exposure time), and does that signal survive
a change of capture session?"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from joblib import Parallel, delayed

from _common import setup, save_table, save_json
from gimre import backbones
from gimre.data import load_metadata, load_image
from gimre.evaluation import make_head, run_protocols, session_decodability, cv_predict
from gimre.handcrafted import colour_features, background_tiles, BACKGROUND_COLS, GLOBAL_COLS
from gimre.metrics import summarise

cfg, _ = setup(__doc__)
meta = load_metadata(cfg)
y = meta.label.values
cache = cfg.path("cache_dir")
paths = [cfg.path("data_dir") / r for r in meta.rel]


def _one(p):
    img = load_image(p, 0.25)
    f, names = colour_features(img)
    return f, names, background_tiles(load_image(p, 0.5), size=112)


cf = cache / "colour_features.npz"
if not cf.exists():
    out = Parallel(n_jobs=8, verbose=5)(delayed(_one)(p) for p in paths)
    F = np.stack([o[0] for o in out]); names = out[0][1]
    # ImageNet ViT-B embedding of the tissue-free (glass) tiles, averaged per image
    net = backbones.load("vit_base")
    bg_emb, n_bg = np.zeros((len(out), 768), np.float32), np.zeros(len(out), int)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        for i, o in enumerate(out):
            if o[2]:
                x = torch.as_tensor(np.stack(o[2])).permute(0, 3, 1, 2).cuda().float() / 255
                x = torch.nn.functional.interpolate(x, size=224, mode="bilinear", align_corners=False)
                bg_emb[i] = net(x).mean(0).cpu().numpy(); n_bg[i] = len(o[2])
    np.savez(cf, F=F, names=np.array(names), bg_emb=bg_emb, n_bg=n_bg)
z = np.load(cf)
F, names, bg_emb, n_bg = z["F"], list(z["names"]), z["bg_emb"], z["n_bg"]
col = lambda cols: F[:, [names.index(c) for c in cols]]
hist_cols = [n for n in names if n.startswith(("rgb", "hsv"))]

feature_sets = {
    "Colour histograms (RGB+HSV, 96)": col(hist_cols),
    "All colour/illumination descriptors (156)": F,
    "Global brightness/contrast/sharpness/tissue (4)": col(GLOBAL_COLS),
    "Background glass colour (4)": col(BACKGROUND_COLS),
    "EXIF exposure time (1)": np.log(meta.exposure_s.values[:, None]),
}
has_bg = n_bg > 0
print(f"images with >=1 tissue-free tile: {has_bg.sum()}/{len(has_bg)}")

head = lambda s: make_head("linear", cfg, s)
rows, preds = [], {}
for name, X in feature_sets.items():
    for proto, (idx, ps) in run_protocols(X.astype(np.float32), meta, head, cfg).items():
        rows.append({"features": name, "task": "IM vs control", "protocol": proto, "n": len(idx),
                     **summarise(y[idx], ps, cfg["bootstrap"])})
        preds[(name, proto)] = (idx, ps[0])
    # capture year from the same features, and within-class (pure acquisition) session decodability
    s = (meta.session.values == "2025").astype(int)
    rows.append({"features": name, "task": "session 2023 vs 2025", "protocol": "P1", "n": len(s),
                 **summarise(s, cv_predict(X.astype(np.float32), s, head, cfg["seeds"][:1], 10), cfg["bootstrap"])})
    rows.append({"features": name, "task": "session within class (AUC)", "protocol": "P1", "n": len(s),
                 "auc": session_decodability(X.astype(np.float32), meta, head)})
    print(f"done {name}", flush=True)

# Background-only deep features (images that have tissue-free tiles)
sub = meta[has_bg].reset_index(drop=True)
Xb = bg_emb[has_bg]
for proto, (idx, ps) in run_protocols(Xb, sub, head, cfg).items():
    rows.append({"features": "Background tiles, ViT-B ImageNet (768)", "task": "IM vs control", "protocol": proto,
                 "n": len(idx), **summarise(sub.label.values[idx], ps, cfg["bootstrap"])})

df = pd.DataFrame(rows)
keep = ["features", "task", "protocol", "n", "auc", "auc_lo", "auc_hi", "bacc", "bacc_lo", "bacc_hi", "sens", "spec"]
save_table(df[[c for c in keep if c in df]], cfg, "t1_shortcut_audit")

# Exposure time per class within the shared 2025 session (Mann-Whitney)
from scipy.stats import mannwhitneyu
m25 = meta[meta.session == "2025"]
u = mannwhitneyu(m25[m25.label == 0].exposure_s, m25[m25.label == 1].exposure_s)
save_json({"exposure_2025_control_median_ms": m25[m25.label == 0].exposure_s.median() * 1000,
           "exposure_2025_IM_median_ms": m25[m25.label == 1].exposure_s.median() * 1000,
           "mannwhitney_p": u.pvalue, "n_with_background_tiles": int(has_bg.sum())}, cfg, "t1_exposure")

# Figure: AUC per feature set and protocol
d = df[df.task == "IM vs control"]
protos = ["P1", "P2_2025to2023", "P2_2023to2025", "P3"]
fs = list(dict.fromkeys(d.features))
fig, ax = plt.subplots(figsize=(9, 4))
wd = 0.8 / len(protos)
for j, p in enumerate(protos):
    v = [d[(d.features == f) & (d.protocol == p)].auc.mean() for f in fs]
    ax.barh(np.arange(len(fs)) + j * wd, v, wd, label=p)
ax.axvline(0.5, c="k", lw=0.8, ls="--")
ax.set_yticks(np.arange(len(fs)) + 0.4 - wd / 2); ax.set_yticklabels(fs, fontsize=8)
ax.set_xlabel("AUC, IM vs control"); ax.set_xlim(0.3, 1); ax.legend(fontsize=8)
plt.tight_layout(); plt.savefig(cfg.path("results_dir") / "figures" / "f1_shortcut_audit.png", dpi=200)
