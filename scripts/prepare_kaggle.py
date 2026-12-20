"""Copy the Kaggle GIM images into the layout the pipeline expects.

    python scripts/prepare_kaggle.py --src path/to/unzipped/kaggle/download

Looks for the two class folders under --src (any folder whose name contains "metaplasia" is IM; one
containing "control" or "normal" is control) and copies the JPEGs to data/gim/intestinal_metaplasia/
and data/gim/control/. Files are copied byte for byte, so the EXIF capture times that the shortcut
audit relies on are kept. File names are not changed (fold assignments refer to them).
"""
import argparse
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def class_of(folder):
    n = folder.name.lower()
    if "metaplasia" in n:
        return "intestinal_metaplasia"
    if "control" in n or "normal" in n:
        return "control"
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, help="folder where the Kaggle archive was unzipped")
    ap.add_argument("--dst", default=str(ROOT / "data" / "gim"))
    a = ap.parse_args()
    src, dst = Path(a.src), Path(a.dst)

    found = {}
    for d in sorted(p for p in src.rglob("*") if p.is_dir()):
        c = class_of(d)
        jpgs = sorted(d.glob("*.jpg")) + sorted(d.glob("*.JPG"))
        if c and jpgs:
            found.setdefault(c, []).extend(jpgs)
    if set(found) != {"control", "intestinal_metaplasia"}:
        raise SystemExit(f"could not find both class folders under {src} (found: {sorted(found)}); "
                         "copy them by hand, see data/README.md")

    for c, files in found.items():
        out = dst / c
        out.mkdir(parents=True, exist_ok=True)
        for f in files:
            t = out / (f.stem + ".jpg")
            if not t.exists():
                shutil.copy2(f, t)
        print(f"{c}: {len(files)} images -> {out}")
    n = sum(len(v) for v in found.values())
    if n != 1037:
        print(f"warning: expected 1,037 images (521 control, 516 IM), found {n}")


if __name__ == "__main__":
    main()
