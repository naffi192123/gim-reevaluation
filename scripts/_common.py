"""Shared helpers for the experiment scripts (lets them run without `pip install -e .`)."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gimre.config import load_config, seed_everything  # noqa: E402


def setup(description, extra_args=None):
    ap = argparse.ArgumentParser(description=description)
    ap.add_argument("--config", default=None, help="YAML config (default configs/default.yaml)")
    for a, kw in (extra_args or {}).items():
        ap.add_argument(a, **kw)
    args = ap.parse_args()
    cfg = load_config(args.config)
    seed_everything(0)
    return cfg, args


def save_table(df, cfg, name, floatfmt=".3f"):
    """Write results/tables/<name>.csv and a Markdown copy."""
    d = cfg.path("results_dir") / "tables"
    df.to_csv(d / f"{name}.csv", index=False)
    with open(d / f"{name}.md", "w", encoding="utf-8") as f:
        f.write(to_markdown(df, floatfmt))
    print(df.to_string(index=False))


def to_markdown(df, floatfmt=".3f"):
    fmt = lambda v: format(v, floatfmt) if isinstance(v, float) else str(v)
    lines = ["| " + " | ".join(map(str, df.columns)) + " |", "|" + "---|" * len(df.columns)]
    lines += ["| " + " | ".join(fmt(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines) + "\n"


def save_json(obj, cfg, name):
    with open(cfg.path("results_dir") / "tables" / f"{name}.json", "w") as f:
        json.dump(obj, f, indent=1, default=float)
