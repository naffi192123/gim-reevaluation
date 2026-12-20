"""Build the paper tables (Tables 1-4, S1-S6) as Word (.docx) and CSV from the files in results/.

Usage:
    python paper/tables/build_tables.py                      # from the repository root -> results/paper/tables
    python paper/tables/build_tables.py --root <repo> --out <folder>

Each table_* function returns dict(label, file, title, df, notes, landscape). Edit wording in the function,
numbers only ever come from results/tables, results/predictions, cache/metadata.csv, configs or src.
Requires pandas, scikit-learn, python-docx.
"""
import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from gimtab import fmt as F  # noqa: E402
from gimtab.data import FINETUNED, IMAGENET, NAMES, PATHOLOGY, Results  # noqa: E402
from gimtab.docx_out import write_csv, write_docx  # noqa: E402

GROUP = {**{m: "Pathology FM" for m in PATHOLOGY}, **{m: "ImageNet" for m in IMAGENET},
         **{m: "ImageNet, fine-tuned" for m in FINETUNED}}
P1_NOTE = ("P1 values are the mean \u00b1 SD over {r} repeats of nested {k}-fold CV, with the range across repeats "
           "in brackets. This spread reflects fold assignment only; it is not a confidence interval and the P1 "
           "estimate is internal (the same images contribute to training and testing across folds).")
BOOT_NOTE = "95% CIs are stratified percentile bootstrap intervals ({b:,} resamples) on a single test set."


def _date(s):
    return pd.Timestamp(s).strftime("%-d %b %Y") if sys.platform != "win32" else pd.Timestamp(s).strftime("%#d %b %Y")


# ----------------------------------------------------------------------------------------------- main tables
def table1(res):
    w = res.table("t0_session_windows")
    c = res.table("t0_sessions_by_class")
    meta = res.metadata()
    rows = []
    for _, r in c.iterrows():
        def win(cls):
            x = w[(w.session_date == r.session_date) & (w.cls == cls)]
            return (f"{x.start.iloc[0]}{F.DASH}{x.end.iloc[0]}", f"{x.exposure_ms_median.iloc[0]:g}") if len(x) else ("\u2013", "\u2013")
        wc, ec = win("control")
        wi, ei = win("intestinal_metaplasia")
        rows.append({"Capture day": _date(r.session_date), "Control, n": int(r.control), "IM, n": int(r.intestinal_metaplasia),
                     "Capture window, control": wc, "Capture window, IM": wi,
                     "Median exposure, ms (control / IM)": f"{ec} / {ei}"})
    rows.append({"Capture day": "Total", "Control, n": int(c.control.sum()), "IM, n": int(c.intestinal_metaplasia.sum()),
                 "Capture window, control": "", "Capture window, IM": "", "Median exposure, ms (control / IM)": ""})
    tm = meta[meta.time_matched]
    lo, hi = tm.datetime.min().strftime("%H:%M"), tm.datetime.max().strftime("%H:%M")
    n_tm = tm.cls.value_counts()
    runs = res.table("t0_filenumber_runs")
    return dict(label="Table 1", file="Table1_capture_sessions",
                title="Internal images by capture day and class, showing the capture-session confound.",
                df=pd.DataFrame(rows),
                notes=[f"Capture time and exposure were read from EXIF metadata of all {len(meta):,} images (Olympus DP26). "
                       f"No capture day in 2023 contains both classes; on {_date(tm.datetime.min())} the two classes overlap only "
                       f"between {lo} and {hi} (time-matched subset, P3: {n_tm.get('control', 0)} control and "
                       f"{n_tm.get('intestinal_metaplasia', 0)} IM images).",
                       f"File numbers form {len(runs)} contiguous single-class runs (t0_filenumber_runs).",
                       "IM, intestinal metaplasia; EXIF, exchangeable image file format."])


def table2(res):
    d = res.table("t2_leakage_audit")
    cfg = res.config()
    n_all = len(cfg["seeds"])
    n_nest = res.nested_seed_count()
    n_inca = len(cfg.get("nested_inca_seeds", []))
    none = d[d.selector.str.startswith("None")].iloc[0]
    rows = [{"Selector": "None (all features)", "Features kept, all-data / nested (mean)": f"{int(none.n_features):,}",
             "Accuracy, all-data protocol (%)": F.mean_sd(none.acc, none.acc_sd, 1, 100),
             "Accuracy, nested protocol (%)": F.mean_sd(none.acc, none.acc_sd, 1, 100),
             "Repeats, all-data / nested": f"{n_all} / {n_all}", "Gap (pp)": "\u2013", "p (corrected t-test)": "\u2013"}]
    for s in ["LASSO", "INCA", "mRMR", "ReliefF", "ANOVA F", "Chi-square"]:
        a = d[(d.selector == s) & d.protocol.str.contains("outside")].iloc[0]
        n = d[(d.selector == s) & d.protocol.str.contains("nested")].iloc[0]
        rows.append({"Selector": "INCA (ViSwNeXtNet)" if s == "INCA" else s,
                     "Features kept, all-data / nested (mean)": f"{a.n_features:.0f} / {n.n_features:.0f}",
                     "Accuracy, all-data protocol (%)": F.mean_sd(a.acc, a.acc_sd, 1, 100),
                     "Accuracy, nested protocol (%)": F.mean_sd(n.acc, n.acc_sd, 1, 100),
                     "Repeats, all-data / nested": f"{n_all} / {n_inca if s == 'INCA' else n_nest}",
                     "Gap (pp)": f"{100 * n.gap_acc:.1f}", "p (corrected t-test)": F.p(n.p_corrected_t)})
    return dict(label="Table 2", file="Table2_leakage_audit",
                title="Feature selection on all images before cross-validation inflates the accuracy of the "
                      "ViSwNeXtNet-style pipeline.",
                df=pd.DataFrame(rows),
                notes=[f"Quadratic SVM on {int(none.n_features):,} ViSwNeXtNet-style deep features (ViT-B/16, ConvNeXt-Tiny and "
                       "Swin-Tiny embeddings of 16 patches per image). All-data protocol: features selected once on all "
                       "1,037 images, then 10-fold CV (published protocol). Nested protocol: selection repeated inside each "
                       "training fold. Accuracy is mean \u00b1 SD over CV repeats; the number of repeats is given per row.",
                       f"Nested selection was run on fewer repeats than the all-data protocol: {n_nest} for mRMR, ReliefF, "
                       f"LASSO, ANOVA F and chi-square, and {n_inca} for INCA (scripts/02_leakage_audit.py; configs/default.yaml).",
                       "Gap: all-data minus nested accuracy, computed from unrounded values. p: Nadeau\u2013Bengio corrected "
                       "resampled t-test on paired per-fold accuracies over the nested repeats; not adjusted for multiple "
                       "comparisons. Published ViSwNeXtNet accuracy: 94.41%.",
                       "CV, cross-validation; INCA, iterative neighbourhood component analysis; LASSO, L1-penalised logistic "
                       "regression; mRMR, minimum redundancy maximum relevance; pp, percentage points; SVM, support vector machine."])


def table3(res):
    b = res.table("t3_benchmark_all")
    b = b[(b.variant == "raw") & (b.input == "tiles20") & (b["head"] == "linear")].set_index("model")
    main = res.table("t3_benchmark_main").set_index("model")
    cfg = res.config()
    rows = []
    for m in PATHOLOGY + IMAGENET:
        r = b.loc[m]
        reps = res.p1_repeat_aucs(m)
        if not np.isclose(reps.mean(), r.P1_auc, atol=5e-4):
            raise ValueError(f"{m}: recomputed P1 AUC {reps.mean()} != table {r.P1_auc}")
        rows.append({"Model": NAMES[m], "Pretraining": GROUP[m],
                     "P1 AUC, mean \u00b1 SD (range)": F.mean_sd_range(reps.mean(), reps.std(ddof=0), reps.min(), reps.max()),
                     "P1 accuracy (%), mean \u00b1 SD": F.mean_sd(r.P1_acc, r.P1_acc_sd, 1, 100),
                     "P2 2025\u21922023 AUC (95% CI)": F.ci(r.P2_2025to2023_auc, r.P2_2025to2023_auc_lo, r.P2_2025to2023_auc_hi),
                     "P2 2023\u21922025 AUC (95% CI)": F.ci(r.P2_2023to2025_auc, r.P2_2023to2025_auc_lo, r.P2_2023to2025_auc_hi),
                     "P3 AUC, mean \u00b1 SD": F.mean_sd(r.P3_auc, r.P3_auc_sd, 3),
                     "Capture-year AUC within class": F.f(main.loc[m, "session_auc_within_class"])})
    for m in FINETUNED:
        c = res.table(f"t3b_{m}").set_index("protocol")
        rows.append({"Model": NAMES[m] + "*", "Pretraining": "ImageNet",
                     "P1 AUC, mean \u00b1 SD (range)": f"{c.loc['P1', 'auc']:.4f} (single run)",
                     "P1 accuracy (%), mean \u00b1 SD": f"{100 * c.loc['P1', 'acc']:.1f} (single run)",
                     "P2 2025\u21922023 AUC (95% CI)": F.ci(c.loc["P2_2025to2023", "auc"], c.loc["P2_2025to2023", "auc_lo"], c.loc["P2_2025to2023", "auc_hi"]),
                     "P2 2023\u21922025 AUC (95% CI)": F.ci(c.loc["P2_2023to2025", "auc"], c.loc["P2_2023to2025", "auc_lo"], c.loc["P2_2023to2025", "auc_hi"]),
                     "P3 AUC, mean \u00b1 SD": F.MISSING, "Capture-year AUC within class": F.MISSING})
    cnt = res.table("t0_sessions_by_class")
    n_all = int(cnt[["control", "intestinal_metaplasia"]].values.sum())
    n23 = int(cnt[cnt.session_date.str.startswith("2023")][["control", "intestinal_metaplasia"]].values.sum())
    return dict(label="Table 3", file="Table3_benchmark", landscape=True,
                title="Frozen pathology foundation models transfer across capture sessions better than ImageNet "
                      "backbones and an end-to-end fine-tuned network, although all models are near ceiling under "
                      "internal cross-validation.",
                df=pd.DataFrame(rows), group_rows=[(0, "Pathology foundation models (frozen, linear probe)"),
                                                   (len(PATHOLOGY), "ImageNet backbones (frozen, linear probe)"),
                                                   (len(PATHOLOGY) + len(IMAGENET), "ImageNet, fine-tuned end to end")],
                notes=["Linear probe on the mean embedding of 20 native-resolution tiles (0.5\u00d7, 224 px), raw colour.",
                       P1_NOTE.format(r=len(cfg["seeds"]), k=cfg["cv_folds"]) +
                       " P1 AUC values were recomputed from the stored out-of-fold predictions and match t3_benchmark_main. "
                       "The stored P1 bootstrap CI (from repeat 0 only) is not reported because it does not describe the "
                       "5-repeat mean.",
                       f"P2: train on one capture year, test on the other (2023 test set n = {n23}; 2025 test set n = "
                       f"{n_all - n23}). "
                       + BOOT_NOTE.format(b=cfg["bootstrap"]),
                       "P3: time-matched subset (101 images), mean \u00b1 SD over CV repeats. Capture-year AUC within class: "
                       "how well the frozen embedding predicts capture year among images of the same class (P1).",
                       "*Trained once (seed 0); no repeat spread exists, so P1 is a single estimate. Not evaluated under P3 "
                       "or for capture year (n.a.).",
                       "AUC, area under the ROC curve; CI, confidence interval; CV, cross-validation; FM, foundation model; "
                       "n.a., not available; SD, standard deviation."])


def table4(res):
    e = res.table("t7_external_validation_raw")
    a = e[e.cohort == "all"].set_index("model")
    order = (sorted([m for m in a.index if m in PATHOLOGY], key=lambda m: -a.loc[m].auc)
             + sorted([m for m in a.index if m not in PATHOLOGY], key=lambda m: -a.loc[m].auc))
    cfg = res.config()
    rows = [{"Model": NAMES[m], "Pretraining": GROUP[m], "Patch AUC (95% CI)": F.ci(r.auc, r.auc_lo, r.auc_hi),
             "BACC (95% CI)": F.ci(r.bacc, r.bacc_lo, r.bacc_hi), "Sensitivity": F.f(r.sens), "Specificity": F.f(r.spec),
             "Patient-level AUC": F.f(r.patient_auc), "Patch AUC, +10% external labels": F.f(r.auc_adapt_10pct)}
            for m in order for r in [a.loc[m]]]
    r0 = a.iloc[0]
    return dict(label="Table 4", file="Table4_external_validation", landscape=True,
                title="Pathology foundation models keep most of their discrimination on an independent external cohort.",
                df=pd.DataFrame(rows),
                notes=[f"Independent test (P4): linear probe trained on all 1,037 internal images and applied unchanged to "
                       f"{int(r0.n):,} patches ({int(r0.n_im):,} IM) from two Colombian sources (HUN, URK; see Table S5); raw colour. "
                       + BOOT_NOTE.format(b=cfg["bootstrap"]),
                       "BACC, sensitivity and specificity use the internal probability threshold of 0.5.",
                       f"Patient level: mean patch logit per hospital, label and patient ({int(r0.n_patients)} groups); "
                       "no CI was computed for patient-level AUC.",
                       "+10% external labels: patch AUC after adding 10% of labelled external patches to probe training "
                       "(single estimate, no CI); per-hospital and 1%/5% results in Table S5.",
                       "AUC, area under the ROC curve; BACC, balanced accuracy; CI, confidence interval; FM, foundation model; "
                       "IM, intestinal metaplasia."])


# ----------------------------------------------------------------------------------------------- supplementary
def tableS1(res):
    reg = res.backbone_registry()
    dim = res.table("t3_benchmark_main").set_index("model").dim
    rows = [{"Model": NAMES[m], "Group": GROUP[m], "Architecture, size and pretraining data (as recorded)": reg[m][2],
             "Embedding size": int(dim.loc[m]), "Hugging Face identifier": reg[m][1]} for m in PATHOLOGY + IMAGENET]
    return dict(label="Table S1", file="TableS1_backbones", landscape=True,
                title="Frozen backbones evaluated.", df=pd.DataFrame(rows),
                notes=["Descriptions and identifiers are taken verbatim from src/gimre/backbones.py; embedding size from "
                       "t3_benchmark_main. All models were used frozen with half-precision inference. For Virchow2 and "
                       "Midnight the class token was concatenated with the mean patch token, as in the model cards.",
                       "FM, foundation model; WSI, whole-slide image."])


DESCRIPTORS = {"Colour histograms (RGB+HSV, 96)": "Colour histograms, RGB + HSV (96)",
               "All colour/illumination descriptors (156)": "All colour and illumination descriptors (156)",
               "Global brightness/contrast/sharpness/tissue (4)": "Brightness, contrast, sharpness, tissue fraction (4)",
               "Background glass colour (4)": "Background glass colour (4)",
               "EXIF exposure time (1)": "EXIF exposure time (1)",
               "Background tiles, ViT-B ImageNet (768)": "Background-only tiles, ViT-B/16 embedding (768)"}


def tableS2(res):
    d = res.table("t1_shortcut_audit")
    cfg = res.config()
    feats = list(dict.fromkeys(d.features))

    def get(f, task, prot):
        x = d[(d.features == f) & (d.task == task) & (d.protocol == prot)]
        return x.iloc[0] if len(x) else None

    rows = []
    for f in feats:
        s, w = get(f, "session 2023 vs 2025", "P1"), get(f, "session within class (AUC)", "P1")
        p1, a, b, p3 = (get(f, "IM vs control", k) for k in ("P1", "P2_2025to2023", "P2_2023to2025", "P3"))
        rows.append({"Descriptor set (features)": DESCRIPTORS.get(f, f), "Images": f"{int(p1.n):,}",
                     "Capture year AUC (95% CI)": F.ci(s.auc, s.auc_lo, s.auc_hi) if s is not None else "not run",
                     "Capture year AUC within class": F.f(w.auc) if w is not None else "not run",
                     "IM AUC, P1 (mean)": F.f(p1.auc),
                     "IM AUC, P2 2025\u21922023 (95% CI)": F.ci(a.auc, a.auc_lo, a.auc_hi) + f" [n = {int(a.n)}]",
                     "IM AUC, P2 2023\u21922025 (95% CI)": F.ci(b.auc, b.auc_lo, b.auc_hi) + f" [n = {int(b.n)}]",
                     "IM AUC, P3 (mean)": F.f(p3.auc) + f" [n = {int(p3.n)}]"})
    import json
    exj = json.load(open(res.tables / "t1_exposure.json"))
    return dict(label="Table S2", file="TableS2_shortcut_audit", landscape=True,
                title="Acquisition descriptors predict capture year, and predict IM only when sessions are pooled.",
                df=pd.DataFrame(rows),
                notes=["Linear probe on simple acquisition descriptors. Capture year (2023 vs 2025) was predicted under P1 "
                       "with one 10-fold CV repeat, so its AUC and bootstrap CI refer to the same run. Within-class capture "
                       "year AUC: capture year predicted among images of one class.",
                       f"IM AUC under P1 and P3 is the mean over {len(cfg['seeds'])} CV repeats. Per-repeat values were not "
                       "saved, so no SD or range can be given (n.a.); the stored repeat-0 CI is not reported because it does "
                       "not describe the mean. P2: stratified percentile bootstrap 95% CIs "
                       f"({cfg['bootstrap']:,} resamples) on the held-out session; test n in square brackets.",
                       f"Background tiles: only {exj['n_with_background_tiles']} images had at least one tissue-free tile. "
                       "Capture year was not modelled for this descriptor set (not run).",
                       f"Median exposure in 2025: {exj['exposure_2025_control_median_ms']:g} ms (control) vs "
                       f"{exj['exposure_2025_IM_median_ms']:g} ms (IM), Mann\u2013Whitney p = {F.p(exj['mannwhitney_p'])}.",
                       "AUC, area under the ROC curve; CI, confidence interval; EXIF, exchangeable image file format; HSV, "
                       "hue-saturation-value; IM, intestinal metaplasia; RGB, red-green-blue."])


def tableS3(res):
    d = res.table("t2b_viswnextnet_cross_session")
    rows = [{"Pipeline": r.pipeline, "Train \u2192 test": f"{r.train}\u2192{r.test}", "Test images": int(r.n_test),
             "AUC": F.f(r.auc), "BACC": F.f(r.bacc), "Accuracy": F.f(r.acc), "Sensitivity": F.f(r.sens),
             "Specificity": F.f(r.spec), "F1": F.f(r.f1), "Brier score": F.f(r.brier), "ECE": F.f(r.ece)}
            for _, r in d.iterrows()]
    return dict(label="Table S3", file="TableS3_viswnextnet_cross_session", landscape=True,
                title="The ViSwNeXtNet-style pipeline does not transfer from the 2023 to the 2025 capture session.",
                df=pd.DataFrame(rows),
                notes=["Cross-session evaluation (P2) of a quadratic SVM on all ViSwNeXtNet-style features and with INCA "
                       "selection (the published configuration), selection fitted on the training session only. Single "
                       "train/test split per direction; confidence intervals were not computed for this analysis (n.a.).",
                       "BACC, balanced accuracy; ECE, expected calibration error (10 bins); INCA, iterative neighbourhood "
                       "component analysis; SVM, support vector machine."])


def tableS4(res):
    t6 = res.table("t6_heads_inputs").set_index("model")
    t5 = res.table("t5_stain_variants_cross_session_auc").set_index("model")
    t5b = res.table("t5b_stain_variants_p1_auc").set_index("model")
    combos = [("full224", "knn", "Whole image, k-NN"), ("full224", "linear", "Whole image, linear"),
              ("tiles20", "knn", "20 tiles, k-NN"), ("tiles20", "linear", "20 tiles, linear"),
              ("tiles20", "abmil", "20 tiles, ABMIL")]
    rows = []
    for m in PATHOLOGY + IMAGENET:
        row = {"Model": NAMES[m]}
        for i, h, lab in combos:
            row[lab] = f"{F.f(t6.loc[m, f'P1_auc {i} {h}'])} / {F.f(t6.loc[m, f'P2_mean_auc {i} {h}'])}"
        rows.append(row)
    a = dict(label="Table S4a", file="TableS4a_heads_inputs", landscape=True,
             title="Native-resolution tiles and a multiple-instance head give the highest cross-session AUC.",
             df=pd.DataFrame(rows),
             notes=["Each cell: P1 AUC (mean over CV repeats) / mean cross-session AUC (unweighted mean of the two P2 "
                    "directions). Raw colour. Values as stored in t6_heads_inputs (three decimals). ABMIL was run on tiles "
                    "only. No SD or CI is available for these summaries.",
                    "ABMIL, attention-based multiple-instance learning; k-NN, k-nearest neighbours."])
    names = {"raw": "Raw colour", "macenko": "Macenko", "reinhard": "Reinhard", "gray": "Greyscale"}
    rows = [{"Model": NAMES[m], **{names[v]: f"{F.f(t5b.loc[m, v])} / {F.f(t5.loc[m, v])}" for v in names}}
            for m in PATHOLOGY + IMAGENET]
    b = dict(label="Table S4b", file="TableS4b_stain_variants",
             title="Stain normalisation does not improve cross-session transfer.",
             df=pd.DataFrame(rows),
             notes=["Each cell: P1 AUC (mean over CV repeats) / mean cross-session AUC (unweighted mean of both P2 "
                    "directions); linear probe on 20 tiles. Single summary values; no SD or CI available."])
    return [a, b]


def tableS5(res):
    out = []
    for variant, tab, lab in [("raw", "t7_external_validation_raw", "a"), ("Macenko", "t7_external_validation_macenko", "b")]:
        e = res.table(tab)
        order = PATHOLOGY + IMAGENET
        rows = []
        for m in order:
            for coh in ["HUN", "URK", "all"]:
                r = e[(e.model == m) & (e.cohort == coh)].iloc[0]
                rows.append({"Model": NAMES[m], "Hospital": "Both" if coh == "all" else coh, "Patches": f"{int(r.n):,}",
                             "Patch AUC (95% CI)": F.ci(r.auc, r.auc_lo, r.auc_hi), "BACC": F.f(r.bacc),
                             "Sensitivity": F.f(r.sens), "Specificity": F.f(r.spec), "Patients": int(r.n_patients),
                             "Patient AUC": F.f(r.patient_auc), "+1%": F.f(r.auc_adapt_1pct),
                             "+5%": F.f(r.auc_adapt_5pct), "+10%": F.f(r.auc_adapt_10pct)})
        out.append(dict(label=f"Table S5{lab}", file=f"TableS5{lab}_external_{variant.lower()}", landscape=True,
                        title=f"External validation by hospital, {variant} input.", df=pd.DataFrame(rows),
                        notes=["Linear probe trained on all internal images, applied unchanged. 95% CIs: stratified "
                               "bootstrap on patches. Sensitivity and specificity at threshold 0.5. +1%, +5%, +10%: patch "
                               "AUC after adding that share of labelled external patches to probe training (single "
                               "estimates). No CI was computed for patient-level or label-adaptation AUC.",
                               "BACC, balanced accuracy; HUN, Hospital Universitario Nacional de Colombia (symptomatic patients); URK, "
                               "asymptomatic volunteers recruited in Nari\u00f1o."]))
    return out


def tableS6(res):
    t = res.table("t4_stats_pathology_vs_imagenet").set_index("model").loc[PATHOLOGY].reset_index()
    rows = [{"Pathology FM": NAMES[r.model], "Comparator": NAMES[r.reference],
             "P1 DeLong p (Holm)": F.p(r.P1_delong_p_holm), "P1 corrected t-test p (Holm)": F.p(r.P1_corrected_t_p_holm),
             "P2 2025\u21922023: AUC vs comparator": f"{F.f(r.P2_2025to2023_auc)} vs {F.f(r.P2_2025to2023_auc_ref)}",
             "P2 2025\u21922023 DeLong p (Holm)": F.p(r.P2_2025to2023_delong_p_holm),
             "P2 2023\u21922025: AUC vs comparator": f"{F.f(r.P2_2023to2025_auc)} vs {F.f(r.P2_2023to2025_auc_ref)}",
             "P2 2023\u21922025 DeLong p (Holm)": F.p(r.P2_2023to2025_delong_p_holm)} for _, r in t.iterrows()]
    return dict(label="Table S6", file="TableS6_pairwise_tests", landscape=True,
                title="Pairwise comparisons of each pathology foundation model with ViT-B/16.", df=pd.DataFrame(rows),
                notes=["Paired DeLong test on the same test images, Holm-adjusted across the five comparisons in each "
                       "protocol. P1 DeLong uses the first CV repeat only; the P1 corrected t-test (Nadeau\u2013Bengio) uses "
                       "per-fold AUC differences over all repeats.",
                       "FM, foundation model."])


def build_all(res):
    main = [table1(res), table2(res), table3(res), table4(res)]
    supp = [tableS1(res), tableS2(res), tableS3(res), *tableS4(res), *tableS5(res), tableS6(res)]
    return main, supp


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=str(HERE.parents[1]))
    ap.add_argument("--out", default=str(HERE.parents[1] / "results" / "paper" / "tables"))
    a = ap.parse_args()
    res = Results(a.root)
    m, s = build_all(res)
    out = Path(a.out)
    for t in m + s:
        print("wrote", write_csv(t, out / "csv"))
    print("wrote", write_docx(m, out / "Tables_main.docx"))
    print("wrote", write_docx(s, out / "Tables_supplementary.docx"))


if __name__ == "__main__":
    main()
