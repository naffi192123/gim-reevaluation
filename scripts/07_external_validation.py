"""Experiment 3 (P4): external validation on the public Colombian GIM cohort
(Harvard Dataverse doi:10.7910/DVN/NVUCW8, CC BY-NC 4.0; HUN and URK hospitals).

Download the six patch archives (patches/HUN/*.zip, patches/URK/*.zip, about 5.9 GB) and unzip each into
data/external/<cohort>/<archive name>/ (scripts/download_data.py does this). Patch labels come from the archive name (control / metaplasia).

Released patches are 512 px at 40x saved as 256 px (about 0.5 um/px, 128 um field). Each model's linear
probe is trained on all 1,037 internal images using the mean of the 20 tile embeddings; because the probe is
linear, an internal image's logit is the mean of its tile logits, so the same probe scores a single external
patch (resized to 224 px) as one tile. Results are reported per patch and per patient (mean patch logit). Reported: AUC, balanced accuracy at
the internal 0.5 threshold, the threshold that would maximise Youden's J externally, Brier and ECE, and a
label-efficient adaptation curve (probe refit with 1/5/10% of external labels, rest held out).
"""
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

from _common import setup, save_table
from gimre import backbones
from gimre.data import load_metadata, StainTransform
from gimre.evaluation import LinearProbe
from gimre.extract import load_features
from gimre.metrics import metrics, bootstrap_ci

cfg, args = setup(__doc__, {"--models": dict(nargs="*", default=None),
                            "--variant": dict(default="raw", choices=["raw", "macenko"]),
                            "--max-per-class": dict(type=int, default=2000, help="cap per cohort and class")})
meta = load_metadata(cfg)
y_int = meta.label.values
ext = cfg.path("external_dir")
EXT = (".png", ".jpg", ".jpeg", ".tif", ".tiff")

rows = []
for p in sorted(ext.rglob("*")):
    if p.suffix.lower() in EXT and ".partial" not in str(p):
        parts = [s.lower() for s in p.relative_to(ext).parts]
        lab = 1 if any("metaplasia" in s for s in parts) else 0 if any("control" in s for s in parts) else None
        if lab is not None:
            pid = next((q for q in p.parts if q[:1] in "HU" and q[1:4].isdigit() and len(q) <= 6), p.parent.name)
            rows.append({"path": p, "cohort": p.relative_to(ext).parts[0], "label": lab, "patient": pid})
E = pd.DataFrame(rows)
if E.empty:
    raise SystemExit(f"no external patches under {ext}; see the docstring for the download steps")
E = (E.groupby(["cohort", "label"], group_keys=False)
      .apply(lambda g: g.sample(min(len(g), args.max_per_class), random_state=0)).reset_index(drop=True))
print(E.groupby(["cohort", "label"]).size())
E[["cohort", "label", "patient"]].assign(file=[p.relative_to(ext).as_posix() for p in E.path]).to_csv(
    cfg.path("results_dir") / "splits" / "external_patches_used.csv", index=False)


def ext_features(model):
    import hashlib                                   # cache keyed by the exact patch list
    h = hashlib.md5("|".join(map(str, E.path)).encode()).hexdigest()[:10]
    f = cfg.path("cache_dir") / "features" / f"external__{model}__{args.variant}__{h}.npy"
    if f.exists():
        return np.load(f)
    net, stain = backbones.load(model), StainTransform(args.variant)
    out = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        for s in range(0, len(E), 64):
            x = np.stack([np.asarray(Image.fromarray(stain(np.asarray(Image.open(p).convert("RGB"))))
                                     .resize((224, 224), Image.BICUBIC)) for p in E.path[s:s + 64]])
            out.append(net(torch.from_numpy(x).permute(0, 3, 1, 2).cuda().float() / 255).cpu().numpy())
    out = np.concatenate(out).astype(np.float32)
    np.save(f, out)
    del net; torch.cuda.empty_cache()
    return out


models = args.models or [m for m in cfg["imagenet_models"] + cfg["pathology_models"]
                         if (cfg.path("cache_dir") / "features" / f"{m}__{args.variant}.npz").exists()]
res, t0 = [], time.time()
for m in models:
    Xi = load_features(cfg, m, args.variant)["tiles"].mean(1)
    Xe = ext_features(m)
    probe = LinearProbe(cfg["heads"]["linear_C_grid"], cfg["inner_folds"]).fit(Xi, y_int)
    for coh in sorted(E.cohort.unique()) + ["all"]:
        k = (E.cohort == coh).values if coh != "all" else np.ones(len(E), bool)
        if len(np.unique(E.label.values[k])) < 2:
            print(f"[skip] {coh}: only one class downloaded", flush=True)
            continue
        ye, z = E.label.values[k], probe.decision(Xe[k])
        p = 1 / (1 + np.exp(-z))
        from sklearn.metrics import roc_curve
        fpr, tpr, thr = roc_curve(ye, p)
        r = {"model": m, "group": backbones.REGISTRY[m][0], "cohort": coh, "n": int(k.sum()), "n_im": int(ye.sum()),
             **metrics(ye, p), "youden_threshold": float(thr[np.argmax(tpr - fpr)])}
        ci = bootstrap_ci(ye, p, cfg["bootstrap"], keys=("auc", "bacc"))
        r.update({"auc_lo": ci["auc"][0], "auc_hi": ci["auc"][1], "bacc_lo": ci["bacc"][0], "bacc_hi": ci["bacc"][1]})
        # label-efficient adaptation: refit on internal + a fraction of external labels, test on the rest
        rng = np.random.default_rng(0)
        idx = np.where(k)[0]
        for frac in (0.01, 0.05, 0.10):
            aucs = []
            for rep in range(5):
                sel = np.concatenate([rng.choice(idx[E.label.values[idx] == c], max(2, int(frac * (E.label.values[idx] == c).sum())),
                                                 replace=False) for c in (0, 1)])
                rest = np.setdiff1d(idx, sel)
                pa = LinearProbe(cfg["heads"]["linear_C_grid"], cfg["inner_folds"], rep).fit_predict(
                    np.concatenate([Xi, Xe[sel]]), np.concatenate([y_int, E.label.values[sel]]), Xe[rest])
                aucs.append(metrics(E.label.values[rest], pa)["auc"])
            r[f"auc_adapt_{int(frac * 100)}pct"] = float(np.mean(aucs))
        # patient level: mean patch logit per (cohort, label, patient)
        g = pd.DataFrame({"key": (E.cohort + "/" + E.label.astype(str) + "/" + E.patient).values[k], "z": z, "y": ye})             .groupby("key").agg(z=("z", "mean"), y=("y", "first"))
        pm = metrics(g.y.values, 1 / (1 + np.exp(-g.z.values)))
        r.update({"n_patients": len(g), "patient_auc": pm["auc"], "patient_bacc": pm["bacc"]})
        res.append(r)
        print(f"{m:14s} {coh:4s} AUC {r['auc']:.3f} BACC {r['bacc']:.3f} [{time.time() - t0:.0f}s]", flush=True)
save_table(pd.DataFrame(res), cfg, f"t7_external_validation_{args.variant}", ".3f")
