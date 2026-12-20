"""Acquisition-level (non-morphological) image descriptors used for the shortcut audit."""
import cv2
import numpy as np

# Beer-Lambert optical density, Io = 255
def optical_density(img):
    return -np.log((img.astype(np.float32) + 1) / 256)


def tissue_mask(img):
    """Tissue = saturated pixels (Otsu on HSV saturation, floor 0.07) that are not near-white glass."""
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    s = hsv[..., 1]
    t, _ = cv2.threshold(s, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    t = max(t, 0.07 * 255)
    m = (s > t).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    return m.astype(bool)


def colour_features(img, bins=16):
    """96 RGB/HSV histogram bins + 48 OD histogram bins + brightness, contrast, sharpness, tissue fraction,
    background glass colour. img: uint8 RGB (any size; ~600 px wide is enough)."""
    f, names = [], []
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    for space, arr, rng in (("rgb", img, (0, 256)), ("hsv", hsv, None)):
        for c in range(3):
            r = rng or ((0, 180) if c == 0 else (0, 256))
            h, _ = np.histogram(arr[..., c], bins=bins, range=r)
            f += list(h / h.sum()); names += [f"{space}{c}_b{b}" for b in range(bins)]
    od = optical_density(img)
    for c in range(3):
        h, _ = np.histogram(od[..., c], bins=bins, range=(0, 3))
        f += list(h / h.sum()); names += [f"od{c}_b{b}" for b in range(bins)]
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32)
    m = tissue_mask(img)
    bg = img[~m] if (~m).sum() > 100 else img.reshape(-1, 3)
    extra = {"brightness": gray.mean(), "contrast": gray.std(), "sharpness": cv2.Laplacian(gray, cv2.CV_32F).var(),
             "tissue_frac": m.mean(), "bg_r": bg[:, 0].mean(), "bg_g": bg[:, 1].mean(), "bg_b": bg[:, 2].mean(),
             "bg_std": bg.std()}
    f += list(extra.values()); names += list(extra)
    return np.array(f, np.float32), names


BACKGROUND_COLS = ["bg_r", "bg_g", "bg_b", "bg_std"]
GLOBAL_COLS = ["brightness", "contrast", "sharpness", "tissue_frac"]


def background_tiles(img, size=112, max_tissue=0.05, max_tiles=8, seed=0):
    """Up to max_tiles tiles that contain (almost) no tissue: pure glass / acquisition signal."""
    m = tissue_mask(img)
    H, W = m.shape
    cand = [(y, x) for y in range(0, H - size + 1, size) for x in range(0, W - size + 1, size)
            if m[y:y + size, x:x + size].mean() < max_tissue]
    rng = np.random.default_rng(seed)
    if len(cand) > max_tiles:
        cand = [cand[i] for i in rng.choice(len(cand), max_tiles, replace=False)]
    return [img[y:y + size, x:x + size] for y, x in cand]
