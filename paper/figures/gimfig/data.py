"""Read-only access to the original experiment outputs (results/tables, results/predictions, cache/metadata.csv).

No value is typed in by hand: every number in a figure comes from one of these files.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

NAMES = {"hoptimus0": "H-optimus-0", "virchow2": "Virchow2", "phikon_v2": "Phikon-v2", "phikon": "Phikon",
         "midnight": "Midnight", "vit_base": "ViT-B/16", "swin_tiny": "Swin-T", "convnext_tiny": "ConvNeXt-T",
         "cnxtgem": "CNXTGeM-style, fine-tuned", "cnxtgem_colouraug": "CNXTGeM-style + colour aug."}
PATHOLOGY = ["hoptimus0", "virchow2", "phikon_v2", "phikon", "midnight"]
IMAGENET = ["vit_base", "swin_tiny", "convnext_tiny"]
FINETUNED = ["cnxtgem", "cnxtgem_colouraug"]


def group_of(model):
    return "pathology" if model in PATHOLOGY else "finetuned" if model in FINETUNED else "imagenet"


class Results:
    """Paths into the gim-reevaluation project folder."""

    def __init__(self, root):
        self.root = Path(root)
        self.tables = self.root / "results" / "tables"
        self.preds = self.root / "results" / "predictions"
        if not self.tables.is_dir():
            raise FileNotFoundError(f"results/tables not found under {self.root}")

    def table(self, name):
        return pd.read_csv(self.tables / f"{name}.csv")

    def metadata(self):
        """Per-image EXIF metadata: cache/metadata.csv if present, else the copy in results/splits."""
        f = self.root / "cache" / "metadata.csv"
        if not f.exists():
            f = self.root / "results" / "splits" / "image_metadata.csv"
        return pd.read_csv(f, parse_dates=["datetime"])

    def predictions(self, model, variant="raw", inp="tiles20", head="linear"):
        f = self.preds / (f"{model}.csv.gz" if model in FINETUNED else f"{model}__{variant}__{inp}__{head}.csv.gz")
        return pd.read_csv(f)

    # ------------------------------------------------------------------ derived, from predictions only
    def p1_repeat_aucs(self, model):
        """AUC of each P1 cross-validation repeat (out-of-fold predictions over all 1,037 images)."""
        p = self.predictions(model)
        p = p[p.protocol == "P1"]
        return pd.Series({int(r): roc_auc_score(g.label, g.prob) for r, g in p.groupby("rep")}, name=model)

    def benchmark(self):
        """Main benchmark rows (raw colour, 20 tiles, linear probe) + the two fine-tuned CNXTGeM-style runs."""
        b = self.table("t3_benchmark_all")
        b = b[(b.variant == "raw") & (b.input == "tiles20") & (b["head"] == "linear")].set_index("model")
        rows = {m: b.loc[m] for m in PATHOLOGY + IMAGENET}
        for m in FINETUNED:
            c = self.table(f"t3b_{m}").set_index("protocol")
            s = {}
            for prot in c.index:
                for k in ("auc", "auc_lo", "auc_hi", "auc_sd", "bacc"):
                    s[f"{prot}_{k}"] = c.loc[prot, k]
            rows[m] = pd.Series(s)
        return rows


def check_close(a, b, what, tol=5e-4):
    if not np.isclose(a, b, atol=tol):
        raise ValueError(f"{what}: recomputed {a:.5f} differs from table {b:.5f}")
