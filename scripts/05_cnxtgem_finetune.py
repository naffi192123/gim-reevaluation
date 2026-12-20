"""Experiment 2b: end-to-end fine-tuned baseline in the style of CNXTGeM (ConvNeXt-T + ECA attention + GeM
pooling), evaluated with P1 (10-fold CV, seed 0) and P2 (cross-session, both directions).

Training details are not fully specified in the CNXTGeM paper; defaults are AdamW (lr 1e-4, wd 0.05),
15 epochs, batch 16, 224 px, flips/rot90. --colour-aug adds strong colour jitter (shortcut ablation).
"""
import time

import numpy as np
import pandas as pd
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from _common import setup, save_table
from gimre.data import load_metadata
from gimre.evaluation import protocol_tasks
from gimre.metrics import summarise

cfg, args = setup(__doc__, {"--epochs": dict(type=int, default=15), "--colour-aug": dict(action="store_true"),
                            "--protocols": dict(nargs="*", default=["P1", "P2"])})
meta = load_metadata(cfg)
y = meta.label.values
DEV = "cuda"


class ECA(nn.Module):
    def __init__(self, k=3):
        super().__init__()
        self.conv = nn.Conv1d(1, 1, k, padding=k // 2, bias=False)

    def forward(self, x):
        w = self.conv(x.mean((2, 3))[:, None]).sigmoid()[:, 0]
        return x * w[..., None, None]


class GeM(nn.Module):
    def __init__(self, p=3.0):
        super().__init__()
        self.p = nn.Parameter(torch.tensor(p))

    def forward(self, x):
        return x.clamp_min(1e-6).pow(self.p).mean((2, 3)).pow(1 / self.p)


class CNXTGeM(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = timm.create_model("convnext_tiny.fb_in1k", pretrained=True, num_classes=0, global_pool="")
        self.eca, self.gem = ECA(), GeM()
        self.norm, self.head = nn.LayerNorm(768), nn.Linear(768, 1)

    def forward(self, x):
        return self.head(self.norm(self.gem(self.eca(self.body(x))))).squeeze(-1)


# images cached once at 256 px
cache = cfg.path("cache_dir") / "images256.npy"
if not cache.exists():
    np.save(cache, np.stack([np.asarray(Image.open(cfg.path("data_dir") / r).convert("RGB").resize((256, 256), Image.BICUBIC))
                             for r in meta.rel]))
IM = torch.from_numpy(np.load(cache)).permute(0, 3, 1, 2)          # uint8 (n,3,256,256)
MEAN = torch.tensor([0.485, 0.456, 0.406], device=DEV).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225], device=DEV).view(1, 3, 1, 1)


def augment(x, g):
    B = x.shape[0]
    i, j = torch.randint(0, 33, (2,), generator=g).tolist()
    x = x[:, :, i:i + 224, j:j + 224]
    if torch.rand(1, generator=g) < .5: x = x.flip(3)
    if torch.rand(1, generator=g) < .5: x = x.flip(2)
    x = torch.rot90(x, int(torch.randint(0, 4, (1,), generator=g)), (2, 3))
    if args.colour_aug:                       # per-image brightness/contrast/saturation/hue-ish channel gains
        gain = 1 + 0.25 * (torch.rand(B, 3, 1, 1, device=x.device) * 2 - 1)
        bright = 0.15 * (torch.rand(B, 1, 1, 1, device=x.device) * 2 - 1)
        x = (x * gain + bright).clamp(0, 1)
        gray = x.mean(1, keepdim=True)
        x = (gray + (x - gray) * (0.6 + 0.8 * torch.rand(B, 1, 1, 1, device=x.device))).clamp(0, 1)
    return x


def train_predict(tr, te, seed):
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    net = CNXTGeM().to(DEV)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-4, weight_decay=0.05)
    steps = args.epochs * int(np.ceil(len(tr) / 16))
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-4, total_steps=steps, pct_start=0.1)
    scaler = torch.cuda.amp.GradScaler()
    yt = torch.as_tensor(y, dtype=torch.float32)
    for ep in range(args.epochs):
        net.train()
        for b in torch.as_tensor(tr)[torch.randperm(len(tr), generator=g)].split(16):
            x = augment(IM[b].to(DEV).float() / 255, g)
            with torch.autocast("cuda", dtype=torch.float16):
                loss = F.binary_cross_entropy_with_logits(net((x - MEAN) / STD), yt[b].to(DEV))
            opt.zero_grad(); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sch.step()
    net.eval(); out = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        for b in torch.as_tensor(te).split(64):
            x = F.interpolate(IM[b].to(DEV).float() / 255, size=224, mode="bilinear", align_corners=False)
            out.append(torch.sigmoid(net((x - MEAN) / STD).float()).cpu())
    del net; torch.cuda.empty_cache()
    return torch.cat(out).numpy()


spec = protocol_tasks(meta, {**cfg, "seeds": [0]}, args.protocols)
tag = "cnxtgem" + ("_colouraug" if args.colour_aug else "")
rows, preds, t0 = [], [], time.time()
for proto, (idx, tasks) in spec.items():
    p = np.full(len(y), np.nan)
    for r, tr, te in tasks:
        p[te] = train_predict(tr, te, seed=0)
        print(f"{tag} {proto} fold done [{time.time() - t0:.0f}s]", flush=True)
    rows.append({"model": tag, "protocol": proto, **summarise(y[idx], [p[idx]], cfg["bootstrap"])})
    preds.append(pd.DataFrame({"protocol": proto, "rep": 0, "rel": meta.rel.values[idx], "label": y[idx], "prob": p[idx]}))
pd.concat(preds).to_csv(cfg.path("results_dir") / "predictions" / f"{tag}.csv.gz", index=False)
save_table(pd.DataFrame(rows), cfg, f"t3b_{tag}", ".4f")
