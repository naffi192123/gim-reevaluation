"""Extract and cache frozen features for every backbone and stain variant (cache/features/<model>__<variant>.npz).

Gated models without approved access are skipped with a message; rerun once access is granted.
"""
from _common import setup
from gimre import backbones
from gimre.data import load_metadata
from gimre.extract import extract

if __name__ == "__main__":
    cfg, args = setup(__doc__, {
        "--models": dict(nargs="*", default=None, help="subset of models (default: all in config)"),
        "--variants": dict(nargs="*", default=None, help="subset of stain variants"),
        "--overwrite": dict(action="store_true"),
    })
    meta = load_metadata(cfg)
    models = args.models or cfg["imagenet_models"] + cfg["pathology_models"]
    variants = args.variants or cfg["stain_variants"]
    for m in models:
        if not backbones.available(m):
            print(f"[skip] {m}: no access to {backbones.REGISTRY[m][1]} (request access on Hugging Face)", flush=True)
            continue
        for v in variants:
            try:
                extract(cfg, meta, m, v, overwrite=args.overwrite)
            except Exception as e:                  # keep going with the other models
                print(f"[fail] {m}/{v}: {type(e).__name__}: {e}", flush=True)
