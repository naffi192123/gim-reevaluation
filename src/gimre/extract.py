"""Cached frozen-feature extraction: whole image, tile grid and (ImageNet models) the 16-patch ViSwNeXtNet input."""
import time

import numpy as np
import torch
import torch.nn.functional as F

from . import backbones
from .data import GIMImages, StainTransform, reinhard_reference


def feature_path(cfg, model, variant):
    d = cfg.path("cache_dir") / "features"
    d.mkdir(parents=True, exist_ok=True)
    return d / f"{model}__{variant}.npz"


def load_features(cfg, model, variant="raw"):
    z = np.load(feature_path(cfg, model, variant))
    return {k: z[k].astype(np.float32) for k in z.files}


def extract(cfg, meta, model, variant, batch=4, workers=6, device="cuda", overwrite=False):
    out = feature_path(cfg, model, variant)
    if out.exists() and not overwrite:
        print(f"[skip] {out.name} exists", flush=True)
        return out
    ref = reinhard_reference(cfg, meta) if variant == "reinhard" else None
    stain = StainTransform(variant, ref)
    inp = cfg["input"]
    ds = GIMImages([cfg.path("data_dir") / r for r in meta["rel"]], stain,
                   inp["full_size"], inp["tile_scale"], inp["tile_size"])
    dl = torch.utils.data.DataLoader(ds, batch_size=batch, num_workers=workers, shuffle=False,
                                     persistent_workers=False)
    net = backbones.load(model, device)
    do_patch16 = inp.get("patch16") and backbones.REGISTRY[model][0] == "imagenet"
    full, tiles, p16 = [], [], []
    t0 = time.time()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        for i, b in enumerate(dl):
            x = b["full"].to(device).float() / 255
            full.append(net(x).cpu())
            tt = b["tiles"].to(device)
            B, T = tt.shape[:2]
            ft = torch.cat([net(c.float() / 255) for c in tt.flatten(0, 1).split(40)])
            tiles.append(ft.view(B, T, -1).cpu())
            if do_patch16:                      # 4x4 grid of 56 px patches, upsampled to 224 (as in the paper)
                p = x.unfold(2, 56, 56).unfold(3, 56, 56).permute(0, 2, 3, 1, 4, 5).reshape(B * 16, 3, 56, 56)
                p = F.interpolate(p, size=224, mode="bicubic", align_corners=False).clamp(0, 1)
                p16.append(net(p).cpu().view(B, -1))
            if i % 50 == 0:
                print(f"  {model}/{variant} {i * batch}/{len(ds)} {time.time() - t0:.0f}s", flush=True)
    res = {"full": torch.cat(full).half().numpy(), "tiles": torch.cat(tiles).half().numpy()}
    if do_patch16:
        res["patch16"] = torch.cat(p16).half().numpy()
    np.savez(out, **res)
    print(f"[done] {out.name} full {res['full'].shape} tiles {res['tiles'].shape} "
          f"{time.time() - t0:.0f}s", flush=True)
    del net
    torch.cuda.empty_cache()
    return out
