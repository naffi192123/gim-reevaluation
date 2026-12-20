"""Build the paper figures (TIFF 600 dpi, PNG 800 dpi, SVG) from the files in results/.

Usage (from the repository root):
    python paper/figures/make_all.py                  # all figures + Table 3 P1 file
    python paper/figures/make_all.py fig4 figS1       # selected items
    python paper/figures/make_all.py --root <repo> --out <output folder>

Output goes to results/paper/figures by default. Requires matplotlib, numpy, pandas, scikit-learn.
"""
import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

ITEMS = {
    "fig1": ("fig1_dataset", "build", "Fig1_dataset_and_protocols"),
    "fig2": ("fig2_shortcut", "build", "Fig2_shortcut_audit"),
    "fig3": ("fig3_leakage", "build", "Fig3_leakage_audit"),
    "fig4": ("fig4_benchmark", "build", "Fig4_benchmark"),
    "fig5": ("fig5_external", "build", "Fig5_external_validation"),
    "figS1": ("figS_supplementary", "build_s1", "FigS1_stain_handling"),
    "figS2": ("figS_supplementary", "build_s2", "FigS2_heads_inputs"),
}


def run(items, root, out):
    import importlib

    import matplotlib.pyplot as plt

    from gimfig.data import Results
    from gimfig.style import save

    res = Results(root)
    written = []
    for it in items:
        if it == "table3":
            from table3_p1_consistent import build_table
            t = build_table(res)
            Path(out).mkdir(parents=True, exist_ok=True)
            f = Path(out) / "Table3_P1_consistent.csv"
            t.to_csv(f, index=False)
            written.append(f)
            continue
        mod, fn, name = ITEMS[it]
        fig = getattr(importlib.import_module(mod), fn)(res)
        written += save(fig, out, name)
        plt.close(fig)
    return written


def cli(default_items=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("items", nargs="*", help=f"any of {list(ITEMS) + ['table3']}")
    ap.add_argument("--root", default=str(HERE.parents[1]))
    ap.add_argument("--out", default=str(HERE.parents[1] / "results" / "paper" / "figures"))
    a = ap.parse_args()
    items = a.items or default_items or list(ITEMS) + ["table3"]
    for f in run(items, a.root, a.out):
        print("wrote", f)


if __name__ == "__main__":
    cli()
