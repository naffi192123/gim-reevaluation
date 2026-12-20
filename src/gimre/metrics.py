"""Classification metrics, bootstrap confidence intervals and paired statistical tests."""
import numpy as np
from scipy import stats
from sklearn.metrics import roc_auc_score


def ece(y, p, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    return sum(abs(p[idx == b].mean() - y[idx == b].mean()) * (idx == b).mean() for b in range(bins) if (idx == b).any())


def metrics(y, p, thr=0.5):
    """y in {0,1} (1 = IM), p = predicted probability of IM."""
    y, p = np.asarray(y), np.asarray(p, float)
    yh = (p >= thr).astype(int)
    tp, tn = ((yh == 1) & (y == 1)).sum(), ((yh == 0) & (y == 0)).sum()
    fp, fn = ((yh == 1) & (y == 0)).sum(), ((yh == 0) & (y == 1)).sum()
    sens, spec = tp / max(tp + fn, 1), tn / max(tn + fp, 1)
    prec = tp / max(tp + fp, 1)
    return {
        "auc": roc_auc_score(y, p) if len(np.unique(y)) == 2 else np.nan,
        "bacc": (sens + spec) / 2, "acc": (yh == y).mean(), "sens": sens, "spec": spec,
        "f1": 2 * prec * sens / max(prec + sens, 1e-12), "brier": np.mean((p - y) ** 2), "ece": ece(y, p),
    }


def bootstrap_ci(y, p, n=2000, seed=0, keys=("auc", "bacc", "sens", "spec", "f1", "brier", "ece")):
    """Stratified percentile bootstrap; returns {key: (lo, hi)}."""
    rng = np.random.default_rng(seed)
    y, p = np.asarray(y), np.asarray(p)
    i0, i1 = np.where(y == 0)[0], np.where(y == 1)[0]
    vals = {k: [] for k in keys}
    for _ in range(n):
        b = np.concatenate([rng.choice(i0, len(i0)), rng.choice(i1, len(i1))])
        m = metrics(y[b], p[b])
        for k in keys:
            vals[k].append(m[k])
    return {k: (np.nanpercentile(v, 2.5), np.nanpercentile(v, 97.5)) for k, v in vals.items()}


def summarise(y, probs, n_boot=2000):
    """probs: list of probability vectors (one per CV repeat). Mean ± sd over repeats, CI from repeat 0."""
    ms = [metrics(y, p) for p in probs]
    out = {}
    for k in ms[0]:
        v = np.array([m[k] for m in ms])
        out[k] = v.mean()
        out[k + "_sd"] = v.std()
    if n_boot:
        for k, (lo, hi) in bootstrap_ci(y, probs[0], n_boot).items():
            out[k + "_lo"], out[k + "_hi"] = lo, hi
    return out


# --------------------------------------------------------------------------- paired tests
def _midrank(x):
    J = np.argsort(x)
    Z = x[J]
    N = len(x)
    T = np.zeros(N)
    i = 0
    while i < N:
        j = i
        while j < N and Z[j] == Z[i]:
            j += 1
        T[i:j] = 0.5 * (i + j - 1) + 1
        i = j
    out = np.empty(N)
    out[J] = T
    return out


def delong(y, p1, p2):
    """Paired DeLong test for two correlated ROC AUCs. Returns (auc1, auc2, z, p)."""
    y = np.asarray(y)
    pos, neg = y == 1, y == 0
    m, n = pos.sum(), neg.sum()
    aucs, V10, V01 = [], [], []
    for p in (np.asarray(p1), np.asarray(p2)):
        tx, ty, tz = _midrank(p[pos]), _midrank(p[neg]), _midrank(np.concatenate([p[pos], p[neg]]))
        auc = (tz[:m].sum() - m * (m + 1) / 2) / (m * n)
        aucs.append(auc)
        V10.append((tz[:m] - tx) / n)
        V01.append(1 - (tz[m:] - ty) / m)
    S10, S01 = np.cov(np.array(V10)), np.cov(np.array(V01))
    S = S10 / m + S01 / n
    var = S[0, 0] + S[1, 1] - 2 * S[0, 1]
    z = (aucs[0] - aucs[1]) / np.sqrt(max(var, 1e-12))
    return aucs[0], aucs[1], z, 2 * stats.norm.sf(abs(z))


def mcnemar(y, yh1, yh2):
    """Exact McNemar test on paired correctness."""
    c1, c2 = np.asarray(yh1) == y, np.asarray(yh2) == y
    b, c = int((c1 & ~c2).sum()), int((~c1 & c2).sum())
    return b, c, stats.binomtest(b, b + c, 0.5).pvalue if b + c else 1.0


def corrected_ttest(diffs, n_train, n_test):
    """Nadeau & Bengio corrected resampled t-test over k folds x r repeats of score differences."""
    d = np.asarray(diffs, float)
    k = len(d)
    var = d.var(ddof=1) * (1 / k + n_test / n_train)
    t = d.mean() / np.sqrt(max(var, 1e-12))
    return t, 2 * stats.t.sf(abs(t), k - 1)


def holm(pvals):
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    run = 0
    for r, i in enumerate(order):
        run = max(run, min(1, (len(p) - r) * p[i]))
        adj[i] = run
    return adj
