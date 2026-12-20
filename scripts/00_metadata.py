"""Experiment 0a: capture-session metadata (EXIF), class x session table, timeline figure, fold splits."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from _common import setup, save_table
from gimre.data import load_metadata
from gimre.evaluation import folds

cfg, _ = setup(__doc__)
meta = load_metadata(cfg)
res = cfg.path("results_dir")

# Table 1: images per capture day and class
t = meta.groupby(["session_date", "cls"]).size().unstack(fill_value=0).reset_index()
t["first_shot"] = meta.groupby("session_date")["datetime"].min().dt.strftime("%H:%M").values
t["last_shot"] = meta.groupby("session_date")["datetime"].max().dt.strftime("%H:%M").values
save_table(t, cfg, "t0_sessions_by_class")

# Per day and class: shooting window and exposure time
g = meta.groupby(["session_date", "cls"])
w = pd.DataFrame({"n": g.size(), "start": g["datetime"].min().dt.strftime("%H:%M"),
                  "end": g["datetime"].max().dt.strftime("%H:%M"),
                  "exposure_ms_median": g["exposure_s"].median() * 1000,
                  "exposure_ms_min": g["exposure_s"].min() * 1000, "exposure_ms_max": g["exposure_s"].max() * 1000,
                  "image_no_min": g["image_no"].min(), "image_no_max": g["image_no"].max()}).reset_index()
save_table(w, cfg, "t0_session_windows")

# Contiguous runs of image numbers per class (file numbering mirrors acquisition order)
m = meta.sort_values("image_no").reset_index(drop=True)
run_id = (m["label"] != m["label"].shift()).cumsum()
runs = m.groupby(run_id).agg(cls=("cls", "first"), first=("image_no", "min"), last=("image_no", "max"),
                             n=("image_no", "size"), session=("session_date", "first")).reset_index(drop=True)
save_table(runs, cfg, "t0_filenumber_runs")

tm = meta[meta.time_matched]
print(f"P3 time-matched subset: {len(tm)} images ({tm.label.sum()} IM, {(1 - tm.label).sum()} control)")
save_table(tm.groupby("cls").size().rename("n").reset_index(), cfg, "t0_time_matched_subset")

# Figure: capture time of every image, by day and class
days = sorted(meta.session_date.unique())
fig, axes = plt.subplots(1, len(days), figsize=(4 * len(days), 3), sharey=True)
for ax, d in zip(np.atleast_1d(axes), days):
    s = meta[meta.session_date == d]
    for lab, c, name in ((0, "#2b6cb0", "control"), (1, "#c05621", "IM")):
        x = s[s.label == lab].minutes / 60
        ax.scatter(x, np.full(len(x), lab) + np.random.default_rng(0).uniform(-.2, .2, len(x)), s=4, c=c, label=name)
    ax.set_title(d); ax.set_xlabel("time of day (h)"); ax.set_yticks([0, 1]); ax.set_yticklabels(["control", "IM"])
plt.tight_layout(); plt.savefig(res / "figures" / "f0_capture_timeline.png", dpi=200); plt.close()

# Fold assignments used by every P1 experiment (released with the paper)
split = meta[["rel", "label", "session", "time_matched"]].copy()
for s in cfg["seeds"]:
    split[f"fold_seed{s}"] = folds(meta.label.values, cfg["cv_folds"], s)
split.to_csv(res / "splits" / "p1_folds.csv", index=False)
print("wrote splits/p1_folds.csv")
