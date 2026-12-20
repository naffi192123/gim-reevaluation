"""Experiment 2: backbone benchmark under leak-free, session-aware protocols.

For every cached backbone x stain variant x input (whole image at 224 / mean of 20 native tiles) x head
(linear probe, k-NN, ABMIL over tiles) it runs P1 (nested 10-fold CV x 5 seeds), P2 (cross-session, both
directions) and P3 (time-matched subset), and measures how well the features encode the capture session
within each class. Results are cached per configuration, so the script resumes where it stopped.
"""
import json
import time

import numpy as np
import pandas as pd

from _common import setup, save_table
from gimre import backbones
from gimre.data import load_metadata
from gimre.evaluation import make_head, run_protocols, session_decodability
from gimre.extract import feature_path, load_features
from gimre.metrics import summarise

cfg, args = setup(__doc__, {"--models": dict(nargs="*", default=None),
                            "--variants": dict(nargs="*", default=None),
                            "--abmil-variants": dict(nargs="*", default=["raw", "macenko"])})
meta = load_metadata(cfg)
y = meta.label.values
out_dir = cfg.path("cache_dir") / "bench"; out_dir.mkdir(exist_ok=True)
pred_dir = cfg.path("results_dir") / "predictions"
models = args.models or cfg["imagenet_models"] + cfg["pathology_models"]
variants = args.variants or cfg["stain_variants"]

t0 = time.time()
for m in models:
    for v in variants:
        if not feature_path(cfg, m, v).exists():
            continue
        feats = load_features(cfg, m, v)
        inputs = {"full224": feats["full"], "tiles20": feats["tiles"].mean(1)}
        configs = [(i, h) for i in inputs for h in ("linear", "knn")]
        if v in args.abmil_variants:
            configs.append(("tiles20", "abmil"))
        for inp, head in configs:
            key = f"{m}__{v}__{inp}__{head}"
            if (out_dir / f"{key}.json").exists():
                continue
            X = feats["tiles"] if head == "abmil" else inputs[inp]
            hf = lambda s, h=head: make_head(h, cfg, s)
            res = run_protocols(X, meta, hf, cfg)
            row = {"model": m, "group": backbones.REGISTRY[m][0], "variant": v, "input": inp, "head": head,
                   "dim": X.shape[-1]}
            preds = []
            for proto, (idx, ps) in res.items():
                s = summarise(y[idx], ps, cfg["bootstrap"])
                row.update({f"{proto}_{k}": val for k, val in s.items()})
                for si, p in enumerate(ps):
                    preds.append(pd.DataFrame({"protocol": proto, "rep": si, "rel": meta.rel.values[idx],
                                               "label": y[idx], "prob": p}))
            if head == "linear":
                row["session_auc_within_class"] = session_decodability(X, meta, hf)
            pd.concat(preds).to_csv(pred_dir / f"{key}.csv.gz", index=False)
            json.dump(row, open(out_dir / f"{key}.json", "w"), default=float)
            print(f"{key:55s} P1 AUC {row['P1_auc']:.3f} BACC {row['P1_bacc']:.3f} | "
                  f"P2 25->23 {row['P2_2025to2023_auc']:.3f} 23->25 {row['P2_2023to2025_auc']:.3f} | "
                  f"P3 {row['P3_auc']:.3f} | sess {row.get('session_auc_within_class', np.nan):.3f} "
                  f"[{time.time() - t0:.0f}s]", flush=True)

# Collect every cached configuration into the benchmark tables
rows = [json.load(open(f)) for f in sorted(out_dir.glob("*.json"))]
df = pd.DataFrame(rows)
save_table(df, cfg, "t3_benchmark_all", ".4f")
main = df[(df["variant"] == "raw") & (df["head"] == "linear") & (df["input"] == "tiles20")].copy()
cols = ["model", "group", "dim", "P1_auc", "P1_auc_lo", "P1_auc_hi", "P1_bacc", "P1_bacc_sd", "P2_2025to2023_auc",
        "P2_2025to2023_bacc", "P2_2023to2025_auc", "P2_2023to2025_bacc", "P3_auc", "session_auc_within_class"]
save_table(main.sort_values("P1_auc", ascending=False)[cols], cfg, "t3_benchmark_main", ".3f")
