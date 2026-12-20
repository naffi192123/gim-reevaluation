# Data

Nothing in this folder is tracked by git except this file. The pipeline expects:

```
data/
  gim/
    control/                   521 JPEGs, e.g. Image_10642.jpg
    intestinal_metaplasia/     516 JPEGs
  external/
    HUN/HUN_metaplasia/...     Colombian cohort patches (one folder per archive)
    URK/...
```

## Internal dataset (Kaggle)

"Histopathology intestinal metaplasia", 1,037 H&E images (2448 x 1920 JPEG, Olympus DP26), one image
per patient: https://www.kaggle.com/datasets/buraktaci/histopathology-intestinal-metaplasia

Download it from the web page, or with the Kaggle CLI (needs an API token in `~/.kaggle/kaggle.json`):

```bash
pip install kaggle
kaggle datasets download -d buraktaci/histopathology-intestinal-metaplasia -p data/kaggle --unzip
python scripts/prepare_kaggle.py --src data/kaggle
```

If `prepare_kaggle.py` cannot recognise the class folders, copy the control images to
`data/gim/control/` and the IM images to `data/gim/intestinal_metaplasia/` yourself. Keep the original
file names and do not re-save the images: the capture-session analysis reads the EXIF timestamps.

Please check the licence on the Kaggle page before redistributing any images.

## External cohort (Harvard Dataverse)

Patches from 205 whole-slide images from two Colombian hospitals (HUN and URK):
"Supplemented data for: Towards deep-learning based detection and quantification of intestinal metaplasia
on digitized gastric biopsies: a multi-expert comparative study", https://doi.org/10.7910/DVN/NVUCW8
(CC BY-NC 4.0 at the time of download).

Only the six patch archives are used (about 5.9 GB):

| Dataverse file id | archive |
|---|---|
| 11802821 | HUN_metaplasia.zip |
| 11803310 | HUN_control_part_a.zip |
| 11803311 | HUN_control_part_b.zip |
| 11802836 | URK_metaplasia.zip |
| 11802915 | URK_control_part_a.zip |
| 11802953 | URK_control_part_b.zip |

`python scripts/download_data.py --skip-weights` downloads and unpacks them (resumable). On Linux/macOS
`bash scripts/download_external.sh` does the same with curl. To do it by hand, download each file from
`https://dataverse.harvard.edu/api/access/datafile/<file id>` and unzip it into
`data/external/<HUN|URK>/<archive name without .zip>/`.

The exact patches used in the paper (2,000 per hospital and class, sampled with a fixed seed) are listed in
`results/splits/external_patches_used.csv`.
