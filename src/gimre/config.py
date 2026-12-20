"""Configuration loading and seeding."""
import os
import random
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]


class Cfg(dict):
    __getattr__ = dict.__getitem__

    def path(self, key):
        p = Path(self[key])
        return p if p.is_absolute() else (ROOT / p).resolve()


def load_config(path=None):
    path = Path(path) if path else ROOT / "configs" / "default.yaml"
    with open(path) as f:
        cfg = Cfg(yaml.safe_load(f))
    for k in ("cache_dir", "results_dir"):
        cfg.path(k).mkdir(parents=True, exist_ok=True)
    for sub in ("tables", "figures", "splits", "predictions"):
        (cfg.path("results_dir") / sub).mkdir(parents=True, exist_ok=True)
    return cfg


def seed_everything(seed=0):
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = False
    except ImportError:
        pass
