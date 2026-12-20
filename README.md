# gim-reevaluation

Code to reproduce our re-evaluation of gastric intestinal metaplasia classifiers: capture-session shortcut
and feature-selection leakage audits, a session-aware benchmark of pathology foundation models, and external
validation on an independent cohort.

This is the code for the paper

> Ab Naffi Ahanger, Assif Assad, Muzafar Ahmad Macha, Muzafar Rasool Bhat. *Shortcut learning,
> feature-selection leakage and distribution shift in deep learning for gastric intestinal metaplasia: a
> re-evaluation with pathology foundation models and external validation.* (under review, 2026)

## Background

Two published studies on the public Kaggle GIM dataset (1,037 H&E images, 521 control and 516 IM) report
94.4% (ViSwNeXtNet) and 99.0% (CNXTGeM) accuracy. The images were photographed on three days in two
years, and the EXIF timestamps show that class and capture session are almost completely confounded:

| capture day | control | IM |
|---|---|---|
| 30 May 2023 | 0 | 101 |
| 31 May 2023 | 111 | 0 |
| 3 May 2025 | 410 | 415 |

We therefore evaluate every model under four protocols:

- **P1**: stratified 10-fold cross-validation, 5 repeats (seeds 0-4), everything nested inside the training folds
- **P2**: train on one capture year, test on the other (2025 -> 2023 and 2023 -> 2025)
- **P3**: the time-matched subset of 3 May 2025 (both classes photographed in the same time window), 5-fold CV x 5
- **P4**: train on all 1,037 internal images, test on the external Colombian cohort (two hospitals)

## Repository layout

```
configs/default.yaml     paths, seeds, models and protocol settings (every script reads it)
src/gimre/               library code: data + EXIF sessions, stain variants, backbones, feature extraction,
                         heads (linear probe, k-NN, ABMIL, quadratic SVM), protocols, feature selectors
                         (INCA, mRMR, ReliefF, LASSO, chi-square, ANOVA), metrics and paired tests
scripts/                 one script per experiment, numbered in the order they were developed
paper/figures/           builds Figures 1-5 and S1-S2 of the paper from results/
paper/tables/            builds Tables 1-4 and S1-S6 (Word + CSV) from results/
results/tables/          result tables from our run (CSV + Markdown)
results/predictions/     per-image out-of-fold probabilities from our run (file names only, no pixels)
results/splits/          P1 fold assignments, per-image EXIF metadata, external patches used
data/                    where you put the datasets (not tracked, see data/README.md)
```

The result tables, predictions and splits from our own run are committed so that the paper figures and
tables can be rebuilt without a GPU, and so that a rerun can be compared against them. Running the
pipeline overwrites them.

## Installation

Developed and run with Python 3.9, PyTorch 2.5.1 and CUDA 12.1.

```bash
git clone https://github.com/naffi192123/gim-reevaluation.git
cd gim-reevaluation
conda env create -f environment.yml
conda activate gimre
```

or, with an existing Python 3.9:

```bash
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
pip install -e .
```

### Model weights

ImageNet backbones (ViT-B/16, ConvNeXt-T, Swin-T) are downloaded by `timm` on first use. The five pathology
foundation models come from Hugging Face:

| name in config | model | Hugging Face repo | access |
|---|---|---|---|
| `phikon` | Phikon | owkin/phikon | open |
| `phikon_v2` | Phikon-v2 | owkin/phikon-v2 | open |
| `virchow2` | Virchow2 | paige-ai/Virchow2 | gated, accept terms |
| `hoptimus0` | H-optimus-0 | bioptimus/H-optimus-0 | gated, accept terms |
| `midnight` | Midnight | kaiko-ai/midnight | open |

Request access to the gated models on their Hugging Face pages, then log in once:

```bash
huggingface-cli login
```

Models without access are skipped with a message, so the rest of the pipeline still runs. The weights keep
their own licences and are not redistributed here. `src/gimre/backbones.py` also supports UNI2-h, CONCH,
H-optimus-1 and Prov-GigaPath (not used in the paper); add them to `pathology_models` in the config to try
them.

## Data

The datasets are not included. Both are public:

1. **Internal dataset**, Kaggle: https://www.kaggle.com/datasets/buraktaci/histopathology-intestinal-metaplasia
2. **External cohort**, Harvard Dataverse: https://doi.org/10.7910/DVN/NVUCW8 (patch archives of the HUN and
   URK hospitals, about 5.9 GB)

Short version:

```bash
kaggle datasets download -d buraktaci/histopathology-intestinal-metaplasia -p data/kaggle --unzip
python scripts/prepare_kaggle.py --src data/kaggle      # -> data/gim/control, data/gim/intestinal_metaplasia
python scripts/download_data.py                          # pathology model weights + external cohort -> data/external
```

Do not re-save or convert the Kaggle images: the capture-session analysis reads their EXIF timestamps.
Full instructions, folder layout and the Dataverse file ids are in [data/README.md](data/README.md).

## Reproducing the paper

Run everything from the repository root. Each script writes its tables to `results/tables/` and its
quick-look figures to `results/figures/`; cached features and intermediate files go to `cache/` (not tracked).
All steps are resumable: finished configurations are skipped when a script is started again.

| step | command | what it does | time* |
|---|---|---|---|
| 1 | `python scripts/00_metadata.py` | reads EXIF, builds sessions, P3 subset and fold splits | 1 min |
| 2 | `python scripts/01_shortcut_audit.py` | shortcut audit: colour, illumination, background glass, exposure | 5 min |
| 3 | `python scripts/download_data.py` | foundation-model weights and external cohort | network |
| 4 | `python scripts/03_extract_features.py` | frozen features, 8 backbones x 4 stain variants | 2-3 h |
| 5 | `python scripts/02_leakage_audit.py` | leakage audit of six feature selectors (needs step 4) | 40 min - 1 h |
| 6 | `python scripts/04_benchmark.py` | benchmark: P1, P2, P3 for every backbone, stain, input and head | ~1 h |
| 7 | `python scripts/05_cnxtgem_finetune.py` | fine-tuned CNXTGeM-style ConvNeXt baseline | ~15 min |
| 8 | `python scripts/05_cnxtgem_finetune.py --colour-aug` | same, with strong colour augmentation | ~15 min |
| 9 | `python scripts/07_external_validation.py` | external validation (P4), raw colour | ~1 h |
| 10 | `python scripts/07_external_validation.py --variant macenko` | external validation, Macenko-normalised | ~1 h |
| 11 | `python scripts/08_stats_figures.py` | paired DeLong / corrected t-tests, summary figures | 1 min |
| 12 | `python paper/figures/make_all.py` | paper figures -> `results/paper/figures/` | 1 min |
| 13 | `python paper/tables/build_tables.py` | paper tables -> `results/paper/tables/` | 1 min |

\* on one laptop RTX 3070 Ti (8 GB); see *Hardware* below.

`run_all.sh` (Linux/macOS) and `run_all.bat` (Windows) run steps 1-13 in this order and write a log per
step to `logs/`. Note that the leakage audit (step 5) uses the 16-patch ImageNet features made in step 4,
which is why it runs after the extraction despite its number.

Optional: `python scripts/06_heatmaps.py` writes tile-level heatmaps for 50 images to `review/` (not
tracked, because it contains dataset images). The paper mentions these but makes no claim based on them.

Useful options: every script takes `--config` to point at another YAML file; `03_extract_features.py`,
`04_benchmark.py` and `07_external_validation.py` take `--models ...` to run a subset, e.g.
`python scripts/04_benchmark.py --models phikon vit_base`.

### Only rebuilding the figures and tables

The committed `results/` folder is enough for steps 12 and 13, which need only pandas, matplotlib,
scikit-learn and python-docx (no GPU, no data):

```bash
python paper/figures/make_all.py
python paper/tables/build_tables.py
```

## Expected outputs

| file in `results/tables/` | paper | contents |
|---|---|---|
| `t0_*` | Table 1, Fig. 1 | images per capture day and class, shooting windows, file-number runs, P3 subset |
| `t1_shortcut_audit`, `t1_exposure.json` | Fig. 2, Table S2 | acquisition-only features under P1-P3 |
| `t2_leakage_audit`, `t2b_viswnextnet_cross_session` | Table 2, Fig. 3, Table S3 | selection outside vs inside CV; INCA pipeline across sessions |
| `t3_benchmark_all`, `t3_benchmark_main`, `t3b_cnxtgem*` | Table 3, Fig. 4 | backbone benchmark and fine-tuned baseline |
| `t4_stats_pathology_vs_imagenet` | Table S6 | paired tests, Holm-adjusted |
| `t5_*`, `t6_heads_inputs` | Tables S4a-b, Fig. S1-S2 | stain variants, heads and inputs |
| `t7_external_validation_raw`, `_macenko` | Table 4, Fig. 5, Tables S5a-b | external cohort, patch and patient level |

Some numbers to check a rerun against (from our run, in the committed tables):

- Leakage (`t2_leakage_audit`): INCA + quadratic SVM reaches 93.9% accuracy when INCA is run once on all
  images (the published protocol) and 90.6% when it is re-run inside each training fold. For LASSO the gap
  is 98.9% vs 90.9%.
- Shortcut (`t1_shortcut_audit`): colour histograms alone give P1 AUC 0.88 for IM vs control and 0.99 for
  capture year, but only 0.57 / 0.66 across sessions.
- Benchmark (`t3_benchmark_main`, raw colour, 20-tile mean, linear probe): P1 AUC is 0.986-1.000 for every
  backbone, while cross-session AUC (2023 -> 2025) ranges from 0.83 (ConvNeXt-T) to 0.99 (Virchow2).
- External (`t7_external_validation_raw`, both hospitals): patch AUC 0.62-0.67 for ImageNet backbones and
  0.79-0.89 for pathology models (Virchow2 0.887, H-optimus-0 0.874).

GPU kernels, cuDNN and library versions can move results in the third decimal; the conclusions should not
change. P1 folds are generated from the seeds; `00_metadata.py` writes them to
`results/splits/p1_folds.csv`, so you can diff them against the committed copy.

## Hardware

All results were produced on a single laptop with an NVIDIA GeForce RTX 3070 Ti Laptop GPU (8 GB VRAM)
under Windows. A CUDA GPU is required for feature extraction, the linear probes (solved in batches on the
GPU), INCA/ReliefF/mRMR and fine-tuning; the paper figure and table builders run on CPU. Models with more
than 200M parameters are loaded in fp16 so that they fit in 8 GB.

Disk: about 3 GB for cached features, 6 GB for the external archives (plus the same again unpacked) and
roughly 10-15 GB of Hugging Face weights. The full pipeline takes about 7-8 hours on the laptop above.

## Notes on the implementation

- The capture session is the year in EXIF `DateTimeOriginal`; P3 is restricted to images taken on 3 May 2025
  inside the time window where both classes were photographed (`src/gimre/data.py`).
- The linear probe chooses C from {1e-4, ..., 10} by inner 5-fold CV (AUC) on the training split only. All
  probes of a protocol are solved together as independent L2-logistic problems on the GPU with L-BFGS and
  scikit-learn's objective (`src/gimre/evaluation.py`).
- INCA follows MATLAB's `fsnca` with one change: the kernel width is calibrated so that each point has about
  20 effective neighbours, because with 36,864 features and sigma = 1 every gradient vanishes
  (`src/gimre/inca.py`). Nested selection was run for 3 CV repeats (2 for INCA, set by
  `leakage.nested_inca_seeds`), the all-data protocol for 5.
- The CNXTGeM-style network is our reimplementation (ConvNeXt-T + ECA + GeM, AdamW, 15 epochs); the
  original training details are not fully published.
- Macenko normalisation uses the default reference of Macenko et al. (2009), so it does not depend on any
  image of this dataset. The Reinhard reference is a label-agnostic mosaic drawn equally from both sessions.

## Citation

If you use this code, please cite the paper (details will be added on publication) and the repository;
see `CITATION.cff`. Please also cite the two datasets:

- Arslan Solmaz, Ö. and Tasci, B. *Histopathology intestinal metaplasia* [data set]. Kaggle.
  https://www.kaggle.com/datasets/buraktaci/histopathology-intestinal-metaplasia
- Cano Ramírez, F.A. et al. (2025). *Supplemented data for: Towards deep-learning based detection and
  quantification of intestinal metaplasia on digitized gastric biopsies: a multi-expert comparative study*
  [data set]. Harvard Dataverse. https://doi.org/10.7910/DVN/NVUCW8

## Licence

The code is released under the MIT licence (see `LICENSE`). The datasets and the foundation-model weights
are not part of this repository and remain under their own licences; the external cohort is CC BY-NC 4.0.

## Contact

Ab Naffi Ahanger, Department of Computer Sciences, Islamic University of Science and Technology, Kashmir,
India (nafee@iust.ac.in). Questions and bug reports are welcome as GitHub issues.
