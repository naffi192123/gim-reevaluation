"""Feature selectors for the leakage audit. Each takes (X, y) and returns selected column indices.
All are fitted on whatever data they are given, so the caller decides whether that is the whole
dataset (paper-style, leaky) or only the training fold (nested, leak-free)."""
import numpy as np
import torch
from sklearn.feature_selection import chi2, f_classif
from sklearn.linear_model import LogisticRegression

from .inca import nca_weights, inca_select

DEV = "cuda"


def _minmax(X):
    lo, hi = X.min(0), X.max(0)
    return (X - lo) / np.where(hi > lo, hi - lo, 1)


def inca(X, y, k=None, lam=1e-5, epochs=10, batch=32, kmin=100, kmax=1000, seed=0):
    """ViSwNeXtNet's INCA: NCA weights, then the top-k prefix with the lowest 1-NN 5-fold CV error."""
    Xn = _minmax(X)
    w = nca_weights(Xn, y, lam=lam, epochs=epochs, batch=batch, seed=seed)
    idx, _ = inca_select(Xn, y, w, kmin=kmin, kmax=kmax, seed=seed)
    return idx


def anova(X, y, k=500, **_):
    f, _ = f_classif(X, y)
    return np.argsort(-np.nan_to_num(f))[:k]


def chi_square(X, y, k=500, **_):
    c, _ = chi2(_minmax(X), y)
    return np.argsort(-np.nan_to_num(c))[:k]


def lasso(X, y, k=500, C=0.05, **_):
    """L1 logistic regression on standardised features; keeps non-zero weights (at most k, largest |w|)."""
    Z = (X - X.mean(0)) / (X.std(0) + 1e-6)
    w = np.abs(LogisticRegression(penalty="l1", C=C, solver="liblinear", max_iter=2000).fit(Z, y).coef_[0])
    nz = np.flatnonzero(w)
    return nz[np.argsort(-w[nz])][:k] if len(nz) else np.argsort(-w)[:k]


def mrmr(X, y, k=500, **_):
    """Greedy mRMR (MID-style with F-statistic relevance and mean |Pearson r| redundancy), on GPU."""
    f, _ = f_classif(X, y)
    rel = torch.as_tensor(np.nan_to_num(f), device=DEV, dtype=torch.float32)
    Z = torch.as_tensor((X - X.mean(0)) / (X.std(0) + 1e-6), device=DEV, dtype=torch.float32)
    n = Z.shape[0]
    red = torch.zeros_like(rel)
    sel = [int(rel.argmax())]
    for t in range(1, k):
        red += (Z[:, sel[-1]] @ Z).abs() / n
        score = rel / rel.max() - red / t
        score[sel] = -float("inf")
        sel.append(int(score.argmax()))
    return np.array(sel)


def relieff(X, y, k=500, n_neighbors=10, **_):
    """ReliefF (Kononenko 1994) with Manhattan distance on min-max features, on GPU."""
    Xn = torch.as_tensor(_minmax(X), device=DEV, dtype=torch.float32)
    yt = torch.as_tensor(y, device=DEV)
    n, d = Xn.shape
    D = torch.zeros(n, n, device=DEV)
    for s in range(0, d, 512):
        D += torch.cdist(Xn[:, s:s + 512], Xn[:, s:s + 512], p=1)
    D.fill_diagonal_(float("inf"))
    w = torch.zeros(d, device=DEV)
    same = yt[:, None] == yt[None, :]
    hits = D.masked_fill(~same, float("inf")).topk(n_neighbors, largest=False).indices
    miss = D.masked_fill(same, float("inf")).topk(n_neighbors, largest=False).indices
    for i in range(n):
        w -= (Xn[hits[i]] - Xn[i]).abs().mean(0)
        w += (Xn[miss[i]] - Xn[i]).abs().mean(0)
    return np.argsort(-(w / n).cpu().numpy())[:k]


SELECTORS = {"INCA": inca, "mRMR": mrmr, "ReliefF": relieff, "LASSO": lasso, "Chi-square": chi_square,
             "ANOVA F": anova}
