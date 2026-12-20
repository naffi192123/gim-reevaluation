"""Read-only access to the original experiment outputs. No value is typed in by hand."""
import ast
import re
from pathlib import Path

import pandas as pd
from sklearn.metrics import roc_auc_score

NAMES = {"hoptimus0": "H-optimus-0", "virchow2": "Virchow2", "phikon_v2": "Phikon-v2", "phikon": "Phikon",
         "midnight": "Midnight", "vit_base": "ViT-B/16", "swin_tiny": "Swin-Tiny", "convnext_tiny": "ConvNeXt-Tiny",
         "cnxtgem": "CNXTGeM-style, fine-tuned", "cnxtgem_colouraug": "CNXTGeM-style + colour augmentation"}
PATHOLOGY = ["hoptimus0", "virchow2", "phikon_v2", "phikon", "midnight"]
IMAGENET = ["vit_base", "swin_tiny", "convnext_tiny"]
FINETUNED = ["cnxtgem", "cnxtgem_colouraug"]


class Results:
    def __init__(self, root):
        self.root = Path(root)
        self.tables = self.root / "results" / "tables"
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
        d = self.root / "results" / "predictions"
        return pd.read_csv(d / (f"{model}.csv.gz" if model in FINETUNED else f"{model}__{variant}__{inp}__{head}.csv.gz"))

    def p1_repeat_aucs(self, model):
        p = self.predictions(model)
        p = p[p.protocol == "P1"]
        return pd.Series({int(r): roc_auc_score(g.label, g.prob) for r, g in p.groupby("rep")})

    def config(self):
        """Minimal reader for the few scalar/list keys used in footnotes (avoids a YAML dependency)."""
        txt = (self.root / "configs" / "default.yaml").read_text()
        out = {}
        for key in ("seeds", "cv_folds", "inner_folds", "bootstrap", "nested_inca_seeds"):
            m = re.search(rf"^\s*{key}:\s*([^#\n]+)", txt, re.M)
            if m:
                out[key] = ast.literal_eval(m.group(1).strip())
        return out

    def backbone_registry(self):
        """REGISTRY dict from src/gimre/backbones.py, parsed without importing torch."""
        src = (self.root / "src" / "gimre" / "backbones.py").read_text()
        for node in ast.parse(src).body:
            if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == "REGISTRY":
                return ast.literal_eval(node.value)
        raise ValueError("REGISTRY not found in backbones.py")

    def nested_seed_count(self):
        """Number of CV repeats used for nested (non-INCA) selection, read from scripts/02_leakage_audit.py."""
        src = (self.root / "scripts" / "02_leakage_audit.py").read_text()
        m = re.search(r"else seeds\[:(\d+)\]", src)
        return int(m.group(1)) if m else None
