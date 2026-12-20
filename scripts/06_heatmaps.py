"""Experiment 4: tile-level heatmaps for pathologist review.

The linear probe is trained on the mean of tile embeddings, so the image logit equals the mean of the
tile logits; each tile's logit is therefore an exact additive explanation. Heatmaps use dense overlapping
tiles (stride 112 px at 0.5x) and out-of-fold probes (P1, seed 0): no image is explained by a model that
saw it in training. Images are written to review/ (git-ignored: the dataset is not public) together with
a blinded rating sheet; the key linking codes to files and labels is kept separately.
"""
import cv2
import numpy as np
import pandas as pd
import torch

from _common import setup
from gimre import backbones
from gimre.data import load_metadata, load_image, grid_tiles
from gimre.evaluation import LinearProbe, folds
from gimre.extract import load_features

cfg, args = setup(__doc__, {"--model": dict(default="auto", help="'auto' = best cross-session linear probe"),
                            "--variant": dict(default="raw")})
if args.model == "auto":                       # best mean P2 AUC among benchmarked raw, tiles20, linear configs
    import json
    rows = [json.load(open(f)) for f in (cfg.path("cache_dir") / "bench").glob("*__raw__tiles20__linear.json")]
    args.model = max(rows, key=lambda r: r["P2_2025to2023_auc"] + r["P2_2023to2025_auc"])["model"]
    print("heatmap model:", args.model)
meta = load_metadata(cfg)
y = meta.label.values
H = cfg["heatmaps"]
out = cfg.path("results_dir").parent / "review"
(out / "heatmaps").mkdir(parents=True, exist_ok=True)

X = load_features(cfg, args.model, args.variant)["tiles"].mean(1)
rng = np.random.default_rng(H["seed"])
pick = np.concatenate([rng.choice(np.where(y == c)[0], H["n_images"] // 2, replace=False) for c in (0, 1)])
rng.shuffle(pick)
f = folds(y, cfg["cv_folds"], 0)
net = backbones.load(args.model)
rows, probes = [], {}
for code, i in enumerate(pick):
    if f[i] not in probes:
        tr = f != f[i]
        probes[f[i]] = LinearProbe(cfg["heads"]["linear_C_grid"], cfg["inner_folds"]).fit(X[tr], y[tr])
    probe = probes[f[i]]
    img = load_image(cfg.path("data_dir") / meta.rel[i], cfg["input"]["tile_scale"])
    tiles, (R, C, y0, x0) = grid_tiles(img, cfg["input"]["tile_size"], H["stride"])
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        t = torch.from_numpy(tiles).permute(0, 3, 1, 2).cuda().float() / 255
        emb = torch.cat([net(c) for c in t.split(32)]).cpu().numpy()
    logit = probe.decision(emb).reshape(R, C)
    # paint each tile's logit over its footprint (averaging overlaps)
    s, st = cfg["input"]["tile_size"], H["stride"]
    acc, cnt = np.zeros(img.shape[:2]), np.zeros(img.shape[:2])
    for r in range(R):
        for c in range(C):
            acc[y0 + r * st:y0 + r * st + s, x0 + c * st:x0 + c * st + s] += logit[r, c]
            cnt[y0 + r * st:y0 + r * st + s, x0 + c * st:x0 + c * st + s] += 1
    hm = np.where(cnt > 0, acc / np.maximum(cnt, 1), 0)
    lim = max(np.abs(logit).max(), 1e-6)
    col = cv2.applyColorMap(np.uint8(np.clip((hm / lim + 1) / 2, 0, 1) * 255), cv2.COLORMAP_JET)[..., ::-1]
    over = (0.6 * img + 0.4 * col).astype(np.uint8)
    over[cnt == 0] = img[cnt == 0]
    panel = np.concatenate([img, np.full((img.shape[0], 16, 3), 255, np.uint8), over], 1)
    name = f"case_{code + 1:03d}.jpg"
    cv2.imwrite(str(out / "heatmaps" / name), panel[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 88])
    p = 1 / (1 + np.exp(-probe.decision(X[i:i + 1])[0]))
    rows.append({"case": name, "rel": meta.rel[i], "label": int(y[i]), "session": meta.session[i], "prob_im": p,
                 "fold": int(f[i]), "C": probe.C_})
    print(name, meta.rel[i], round(float(p), 3), flush=True)

key = pd.DataFrame(rows)
key.to_csv(out / "heatmap_key.csv", index=False)
sheet = key[["case"]].copy()
for c in ("im_present_0_1", "hot_regions_on_goblet_cells_0_3", "hot_regions_on_artefact_or_background_0_3",
          "cold_regions_on_metaplastic_glands_0_3", "comments"):
    sheet[c] = ""
sheet.to_csv(out / "pathologist_rating_sheet.csv", index=False)
print(f"wrote {len(key)} heatmaps to {out}")
