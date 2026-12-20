"""Image listing, EXIF capture-session metadata, stain variants and image tiling."""
import glob
import os
import re
from datetime import datetime

import numpy as np
import pandas as pd
import torch
from PIL import Image

CLASSES = ["control", "intestinal_metaplasia"]       # label 0, 1


# --------------------------------------------------------------------------- metadata
def _exif(path):
    ex = Image.open(path).getexif()
    sub = ex.get_ifd(0x8769)
    dt = sub.get(36868) or ex.get(306)                 # DateTimeOriginal, else DateTime
    exp = sub.get(33434)                               # ExposureTime (s)
    return {
        "datetime": datetime.strptime(dt, "%Y:%m:%d %H:%M:%S") if dt else None,
        "exposure_s": float(exp) if exp is not None else np.nan,
        "camera": f"{ex.get(271, '')} {ex.get(272, '')}".strip(),
    }


def build_metadata(data_dir):
    """One row per image: path, label, image number, capture time, session, exposure."""
    rows = []
    for lab, cls in enumerate(CLASSES):
        for p in sorted(glob.glob(os.path.join(data_dir, cls, "*.jpg"))):
            m = re.search(r"(\d+)", os.path.basename(p))
            rows.append({"rel": f"{cls}/{os.path.basename(p)}", "label": lab, "cls": cls,
                         "image_no": int(m.group(1)) if m else -1, **_exif(p)})
    df = pd.DataFrame(rows)
    df["session_date"] = df["datetime"].dt.strftime("%Y-%m-%d")
    df["session"] = df["datetime"].dt.strftime("%Y")
    df["minutes"] = df["datetime"].dt.hour * 60 + df["datetime"].dt.minute + df["datetime"].dt.second / 60
    df["time_matched"] = False
    # P3: images from a session that holds both classes, shot inside the time window where both overlap
    for d, g in df.groupby("session_date"):
        if g["label"].nunique() < 2:
            continue
        lo = max(g.loc[g.label == c, "minutes"].min() for c in (0, 1))
        hi = min(g.loc[g.label == c, "minutes"].max() for c in (0, 1))
        df.loc[g.index, "time_matched"] = g["minutes"].between(lo, hi)
    return df


def load_metadata(cfg):
    path = cfg.path("cache_dir") / "metadata.csv"
    if not path.exists():
        build_metadata(cfg.path("data_dir")).to_csv(path, index=False)
    df = pd.read_csv(path, parse_dates=["datetime"])
    df["session"] = df["session"].astype(str)
    return df


# --------------------------------------------------------------------------- stain variants
class StainTransform:
    """raw | macenko | reinhard | gray, applied to a uint8 RGB numpy image."""

    def __init__(self, variant, reinhard_ref=None):
        self.variant = variant
        self.failures = 0
        if variant == "macenko":
            import torchstain
            # Default reference stain matrix and max concentrations (Macenko et al. 2009),
            # so the normaliser does not depend on any image of this dataset.
            self.norm = torchstain.normalizers.MacenkoNormalizer(backend="numpy")
        elif variant == "reinhard":
            import torchstain
            self.norm = torchstain.normalizers.ReinhardNormalizer(backend="numpy")
            self.norm.fit(reinhard_ref)

    def __call__(self, img):
        if self.variant == "raw":
            return img
        if self.variant == "gray":
            g = np.asarray(Image.fromarray(img).convert("L"))
            return np.repeat(g[..., None], 3, 2)
        try:
            out = self.norm.normalize(img, stains=False)[0] if self.variant == "macenko" else self.norm.normalize(img)
            return np.clip(np.asarray(out), 0, 255).astype(np.uint8)
        except Exception:                                 # Macenko can fail on near-empty images
            self.failures += 1
            return img


def reinhard_reference(cfg, meta, n_per_session=10, seed=0):
    """Label-agnostic Reinhard target: a mosaic of random images drawn equally from each session."""
    rng = np.random.default_rng(seed)
    tiles = []
    for s, g in meta.groupby("session"):
        for rel in rng.choice(g["rel"].values, n_per_session, replace=False):
            tiles.append(np.asarray(Image.open(cfg.path("data_dir") / rel).convert("RGB").resize((256, 200))))
    return np.concatenate(tiles, 0)


# --------------------------------------------------------------------------- tiling
def grid_tiles(img, size, stride=None):
    """Centre-cropped grid of size x size tiles from an HxWx3 array. Returns (T,size,size,3), (rows, cols, y0, x0)."""
    stride = stride or size
    H, W = img.shape[:2]
    rows, cols = (H - size) // stride + 1, (W - size) // stride + 1
    y0 = (H - ((rows - 1) * stride + size)) // 2
    x0 = (W - ((cols - 1) * stride + size)) // 2
    t = [img[y0 + r * stride:y0 + r * stride + size, x0 + c * stride:x0 + c * stride + size]
         for r in range(rows) for c in range(cols)]
    return np.stack(t), (rows, cols, y0, x0)


class GIMImages(torch.utils.data.Dataset):
    """Yields the whole image at full_size and a grid of tiles from the downsampled image (uint8, CHW)."""

    def __init__(self, paths, stain, full_size=224, tile_scale=0.5, tile_size=224, tiles=True):
        self.paths, self.stain = list(paths), stain
        self.full_size, self.tile_scale, self.tile_size, self.tiles = full_size, tile_scale, tile_size, tiles

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        im = Image.open(self.paths[i]).convert("RGB")
        W, H = im.size
        small = np.asarray(im.resize((round(W * self.tile_scale), round(H * self.tile_scale)), Image.BICUBIC))
        small = self.stain(small)                                  # stain normalise once, at tile scale
        full = np.asarray(Image.fromarray(small).resize((self.full_size, self.full_size), Image.BICUBIC))
        out = {"full": torch.from_numpy(full.copy()).permute(2, 0, 1)}
        if self.tiles:
            t, _ = grid_tiles(small, self.tile_size)
            out["tiles"] = torch.from_numpy(t.copy()).permute(0, 3, 1, 2)
        return out


def load_image(path, scale=1.0):
    im = Image.open(path).convert("RGB")
    if scale != 1.0:
        im = im.resize((round(im.size[0] * scale), round(im.size[1] * scale)), Image.BICUBIC)
    return np.asarray(im)
