"""Table 3, P1 column made internally consistent.

The stored P1 AUC in t3_benchmark_main.csv is the mean over 5 CV repeats, but its 95% CI is a bootstrap of
repeat 0 alone (gimre.metrics.summarise). This script writes both consistent pairings, computed only from the
stored out-of-fold predictions and tables:
  * recommended: mean AUC over the 5 repeats with SD and min-max across repeats (no CI);
  * alternative: repeat-0 AUC with its own repeat-0 bootstrap 95% CI (the CI already in the table).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pandas as pd  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

from gimfig.data import FINETUNED, IMAGENET, NAMES, PATHOLOGY, Results, check_close  # noqa: E402


def build_table(res: Results):
    rows = res.benchmark()
    out = []
    for m in PATHOLOGY + IMAGENET + FINETUNED:
        r = rows[m]
        if m in FINETUNED:
            p = res.predictions(m)
            p = p[p.protocol == "P1"]
            a0 = roc_auc_score(p.label, p.prob)
            check_close(a0, r["P1_auc"], f"{m} P1 AUC")
            out.append(dict(model=NAMES[m], n_repeats=1, P1_auc_mean=a0, P1_auc_sd=float("nan"),
                            P1_auc_min=a0, P1_auc_max=a0, P1_auc_rep0=a0,
                            P1_auc_rep0_ci_lo=r["P1_auc_lo"], P1_auc_rep0_ci_hi=r["P1_auc_hi"]))
            continue
        reps = res.p1_repeat_aucs(m)
        check_close(reps.mean(), r["P1_auc"], f"{m} P1 mean AUC")
        out.append(dict(model=NAMES[m], n_repeats=len(reps), P1_auc_mean=reps.mean(), P1_auc_sd=reps.std(ddof=0),
                        P1_auc_min=reps.min(), P1_auc_max=reps.max(), P1_auc_rep0=reps.loc[0],
                        P1_auc_rep0_ci_lo=r["P1_auc_lo"], P1_auc_rep0_ci_hi=r["P1_auc_hi"]))
    t = pd.DataFrame(out)
    t["mean_inside_rep0_ci"] = (t.P1_auc_mean >= t.P1_auc_rep0_ci_lo) & (t.P1_auc_mean <= t.P1_auc_rep0_ci_hi)
    t["P1_report_recommended"] = [f"{a:.4f} \u00b1 {s:.4f} (range {lo:.4f}\u2013{hi:.4f})" if s == s else f"{a:.4f} (single run)"
                                  for a, s, lo, hi in zip(t.P1_auc_mean, t.P1_auc_sd, t.P1_auc_min, t.P1_auc_max)]
    t["P1_report_alternative"] = [f"{a:.3f} ({lo:.3f}\u2013{hi:.3f})" for a, lo, hi in
                                  zip(t.P1_auc_rep0, t.P1_auc_rep0_ci_lo, t.P1_auc_rep0_ci_hi)]
    return t


if __name__ == "__main__":
    from make_all import cli
    cli(["table3"])
