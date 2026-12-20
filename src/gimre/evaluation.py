"""Classification heads and the leak-free evaluation protocols (P1 nested CV, P2 cross-session, P3 time-matched).

All preprocessing (standardisation) and hyper-parameter choice happen inside the training split only.
Linear probes for all folds, seeds and inner-CV candidates are solved together as one batch on the GPU.
"""
import numpy as np
import torch
from sklearn.model_selection import StratifiedKFold

DEV = "cuda" if torch.cuda.is_available() else "cpu"


# --------------------------------------------------------------------------- heads
def _standardise(Xtr, Xte):
    mu, sd = Xtr.mean(0, keepdims=True), Xtr.std(0, keepdims=True)
    sd = np.where(sd < 1e-8, 1, sd)                    # constant features: scale 1, as sklearn
    return (Xtr - mu) / sd, (Xte - mu) / sd


def batched_logreg(X, y, M, Cs, iters=500, chunk=600):
    """Solve many independent L2 logistic regressions at once on the GPU.

    Problem j uses training rows M[:, j] (bool), its own standardisation (mean/sd of those rows) and
    regularisation C_j, with sklearn's objective C*sum(logloss) + ||w||^2/2 (scaled by 1/(C n_j)).
    Returns logits Z (n, P) for every row and every problem.
    """
    X = torch.as_tensor(X, dtype=torch.float32, device=DEV)
    Y = torch.as_tensor(y, dtype=torch.float32, device=DEV)[:, None]
    Zs = []
    for s in range(0, M.shape[1], chunk):
        m = torch.as_tensor(M[:, s:s + chunk], dtype=torch.float32, device=DEV)
        C = torch.as_tensor(np.asarray(Cs[s:s + chunk]), dtype=torch.float32, device=DEV)
        nj = m.sum(0)
        mu = X.T @ m / nj                                  # (d, P)
        sd = ((X * X).T @ m / nj - mu * mu).clamp_min(0).sqrt()
        sd = torch.where(sd < 1e-4, torch.ones_like(sd), sd)
        P = m.shape[1]
        W = torch.zeros(X.shape[1], P, device=DEV, dtype=torch.float32, requires_grad=True)
        b = torch.zeros(P, device=DEV, dtype=torch.float32, requires_grad=True)
        opt = torch.optim.LBFGS([W, b], lr=1, max_iter=iters, tolerance_grad=1e-7, tolerance_change=1e-10,
                                history_size=20, line_search_fn="strong_wolfe")

        def logits():
            We = W / sd
            return X @ We + (b - (mu * We).sum(0))

        def closure():
            opt.zero_grad()
            bce = torch.nn.functional.binary_cross_entropy_with_logits(logits(), Y.expand(-1, P), reduction="none")
            loss = ((bce * m).sum(0) / nj + (W * W).sum(0) / (2 * C * nj)).sum()
            loss.backward()
            return loss

        opt.step(closure)
        with torch.no_grad():
            Zs.append(logits().cpu().numpy())
    return np.concatenate(Zs, 1)


def linear_probe_tasks(X, y, tasks, Cs, inner=5, seed=0):
    """Nested linear probe for a list of (train_idx, test_idx) tasks. For each task, C is chosen by inner
    stratified CV (mean AUC) on its training rows only, then the probe is refit on all training rows.
    Returns (list of test probabilities, list of chosen C)."""
    from sklearn.metrics import roc_auc_score
    n = len(y)
    best = [Cs[0]] * len(tasks)
    if len(Cs) > 1:                                         # stage 1: inner-CV problems, all at once
        cols, Cv, evals = [], [], []
        for t, (tr, _) in enumerate(tasks):
            for a, b in StratifiedKFold(inner, shuffle=True, random_state=seed).split(tr, y[tr]):
                m = np.zeros(n, bool); m[tr[a]] = True
                for ci, C in enumerate(Cs):
                    cols.append(m); Cv.append(C); evals.append((t, ci, tr[b]))
        Z = batched_logreg(X, y, np.stack(cols, 1), np.array(Cv))
        score = np.zeros((len(tasks), len(Cs)))
        for j, (t, ci, vb) in enumerate(evals):
            score[t, ci] += roc_auc_score(y[vb], Z[vb, j]) if len(np.unique(y[vb])) == 2 else 0.5
        best = [Cs[int(np.argmax(s))] for s in score]
    M = np.zeros((n, len(tasks)), bool)                     # stage 2: refit with the chosen C
    for t, (tr, _) in enumerate(tasks):
        M[tr, t] = True
    Z = batched_logreg(X, y, M, np.array(best))
    return [1 / (1 + np.exp(-Z[te, t])) for t, (_, te) in enumerate(tasks)], best


class LinearProbe:
    """Standardise + L2 logistic regression; C picked by inner stratified CV (AUC) on the training data."""

    def __init__(self, Cs=(1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0), inner=5, seed=0):
        self.Cs, self.inner, self.seed = list(Cs), inner, seed

    def fit_predict(self, Xtr, ytr, Xte):
        X = np.concatenate([Xtr, Xte])
        y = np.concatenate([ytr, np.zeros(len(Xte), int)])  # test labels are never used
        tr, te = np.arange(len(Xtr)), np.arange(len(Xtr), len(X))
        p, best = linear_probe_tasks(X, y, [(tr, te)], self.Cs, self.inner, self.seed)
        self.C_ = best[0]
        return p[0]

    def fit(self, X, y):
        """Fit on all rows with inner-CV C; exposes coef_/intercept_ on standardised inputs."""
        from sklearn.linear_model import LogisticRegression
        self.fit_predict(X, y, X[:1])
        self.mu_, sd = X.mean(0), X.std(0)
        self.sd_ = np.where(sd < 1e-4, 1, sd)
        lr = LogisticRegression(C=self.C_, max_iter=5000).fit((X - self.mu_) / self.sd_, y)
        self.coef_, self.intercept_ = lr.coef_[0], lr.intercept_[0]
        return self

    def decision(self, X):
        return ((X - self.mu_) / self.sd_) @ self.coef_ + self.intercept_


class KNN:
    def __init__(self, k=20):
        self.k = k

    def fit_predict(self, Xtr, ytr, Xte):
        Xtr_s, Xte_s = _standardise(Xtr, Xte)
        a = torch.nn.functional.normalize(torch.as_tensor(Xtr_s, device=DEV, dtype=torch.float32), dim=1)
        b = torch.nn.functional.normalize(torch.as_tensor(Xte_s, device=DEV, dtype=torch.float32), dim=1)
        sim, idx = (b @ a.T).topk(self.k, dim=1)
        w = torch.softmax(sim / 0.07, 1)
        return (w * torch.as_tensor(ytr, device=DEV, dtype=torch.float32)[idx]).sum(1).cpu().numpy()


class ABMIL(torch.nn.Module):
    """Gated attention MIL (Ilse et al. 2018) over the tile embeddings of one image."""

    def __init__(self, d, h=128, dropout=0.25):
        super().__init__()
        self.proj = torch.nn.Sequential(torch.nn.Linear(d, h), torch.nn.GELU(), torch.nn.Dropout(dropout))
        self.a, self.g = torch.nn.Linear(h, h), torch.nn.Linear(h, h)
        self.w, self.cls = torch.nn.Linear(h, 1), torch.nn.Linear(h, 1)

    def forward(self, x):                                  # x: (B,T,d)
        h = self.proj(x)
        att = self.w(torch.tanh(self.a(h)) * torch.sigmoid(self.g(h))).squeeze(-1)
        att = torch.softmax(att, 1)
        return self.cls((att[..., None] * h).sum(1)).squeeze(-1), att


class ABMILHead:
    def __init__(self, hidden=128, epochs=40, lr=5e-4, weight_decay=1e-4, dropout=0.25, seed=0):
        self.kw = dict(h=hidden, dropout=dropout)
        self.epochs, self.lr, self.wd, self.seed = epochs, lr, weight_decay, seed

    def fit_predict(self, Xtr, ytr, Xte):                  # X: (n,T,d)
        torch.manual_seed(self.seed)
        flat = Xtr.reshape(-1, Xtr.shape[-1])
        mu, sd = flat.mean(0), flat.std(0) + 1e-6
        A = torch.as_tensor((Xtr - mu) / sd, dtype=torch.float32, device=DEV)
        B = torch.as_tensor((Xte - mu) / sd, dtype=torch.float32, device=DEV)
        Y = torch.as_tensor(ytr, dtype=torch.float32, device=DEV)
        self.net = ABMIL(A.shape[-1], **self.kw).to(DEV)
        opt = torch.optim.AdamW(self.net.parameters(), lr=self.lr, weight_decay=self.wd)
        g = torch.Generator(device="cpu").manual_seed(self.seed)
        for _ in range(self.epochs):
            self.net.train()
            for idx in torch.randperm(len(A), generator=g).split(32):
                logit, _ = self.net(A[idx])
                loss = torch.nn.functional.binary_cross_entropy_with_logits(logit, Y[idx])
                opt.zero_grad(); loss.backward(); opt.step()
        self.net.eval()
        with torch.no_grad():
            return torch.sigmoid(self.net(B)[0]).cpu().numpy()


class QuadraticSVM:
    """MATLAB-style 'Quadratic SVM' used by ViSwNeXtNet: standardised inputs, (x.z/d + 1)^2 kernel, C = 1.
    Kernel computed on the GPU. Returns sigmoid(decision) so that 0.5 is the SVM decision boundary."""

    def fit_predict(self, Xtr, ytr, Xte):
        from sklearn.svm import SVC
        Xtr_s, Xte_s = _standardise(Xtr, Xte)
        a = torch.as_tensor(Xtr_s, dtype=torch.float64, device=DEV)
        b = torch.as_tensor(Xte_s, dtype=torch.float64, device=DEV)
        g = 1.0 / a.shape[1]
        Ktr = ((g * a @ a.T + 1) ** 2).cpu().numpy()
        Kte = ((g * b @ a.T + 1) ** 2).cpu().numpy()
        dec = SVC(kernel="precomputed", C=1).fit(Ktr, ytr).decision_function(Kte)
        return 1 / (1 + np.exp(-dec))


def make_head(name, cfg, seed=0):
    if name == "qsvm":
        return QuadraticSVM()
    h = cfg["heads"]
    if name == "linear":
        return LinearProbe(h["linear_C_grid"], cfg["inner_folds"], seed)
    if name == "knn":
        return KNN(h["knn_k"])
    if name == "abmil":
        return ABMILHead(**h["abmil"], seed=seed)
    raise KeyError(name)


# --------------------------------------------------------------------------- protocols
def folds(y, n_folds, seed):
    f = np.empty(len(y), int)
    for k, (_, te) in enumerate(StratifiedKFold(n_folds, shuffle=True, random_state=seed).split(np.zeros(len(y)), y)):
        f[te] = k
    return f


def cv_tasks(y, seeds, n_folds, idx=None):
    """[(rep, train_idx, test_idx)] over seeds x folds; idx restricts to a subset (global indices)."""
    idx = np.arange(len(y)) if idx is None else np.asarray(idx)
    out = []
    for r, s in enumerate(seeds):
        f = folds(y[idx], n_folds, s)
        out += [(r, idx[f != k], idx[f == k]) for k in range(n_folds)]
    return out


def predict_tasks(X, y, tasks, head_fn):
    """Probabilities for each task's test rows. Linear probes are solved in one batch on the GPU."""
    h = head_fn(0)
    if isinstance(h, LinearProbe):
        return linear_probe_tasks(X, y, [(tr, te) for _, tr, te in tasks], h.Cs, h.inner, h.seed)[0]
    return [head_fn(r).fit_predict(X[tr], y[tr], X[te]) for r, tr, te in tasks]


def _assemble(n, tasks, probs):
    out = {r: np.full(n, np.nan) for r in sorted({t[0] for t in tasks})}
    for (r, _, te), p in zip(tasks, probs):
        out[r][te] = p
    return out


def cv_predict(X, y, head_fn, seeds, n_folds=10):
    """Out-of-fold probabilities, one vector per seed. head_fn(seed) -> head."""
    tasks = cv_tasks(y, seeds, n_folds)
    out = _assemble(len(y), tasks, predict_tasks(X, y, tasks, head_fn))
    return [out[r] for r in sorted(out)]


def split_predict(X, y, train, test, head_fn):
    return predict_tasks(X, y, [(0, np.where(train)[0], np.where(test)[0])], head_fn)[0]


def protocol_tasks(meta, cfg, protocols=("P1", "P2", "P3")):
    """{protocol_key: (index array, [(rep, train_idx, test_idx)])}."""
    y = meta["label"].values
    sess = meta["session"].values
    spec = {}
    if "P1" in protocols:
        spec["P1"] = (np.arange(len(y)), cv_tasks(y, cfg["seeds"], cfg["cv_folds"]))
    if "P2" in protocols:
        a, b = cfg["session_split"]["train"], cfg["session_split"]["test"]
        for tr, te in ((a, b), (b, a)):
            spec[f"P2_{tr}to{te}"] = (np.where(sess == te)[0], [(0, np.where(sess == tr)[0], np.where(sess == te)[0])])
    if "P3" in protocols:
        # small subset (about 100 images, 13 IM): 5-fold CV so every test fold holds IM images
        idx = np.where(meta["time_matched"].values)[0]
        spec["P3"] = (idx, cv_tasks(y, cfg["seeds"], 5, idx))
    return spec


def run_protocols(X, meta, head_fn, cfg, protocols=("P1", "P2", "P3")):
    """Returns {protocol_key: (index array, list of prob vectors)}; all tasks are solved together."""
    y = meta["label"].values
    spec = protocol_tasks(meta, cfg, protocols)
    allt = [t for _, ts in spec.values() for t in ts]
    probs = predict_tasks(X, y, allt, head_fn)
    res, k = {}, 0
    for key, (idx, ts) in spec.items():
        out = _assemble(len(y), ts, probs[k:k + len(ts)]); k += len(ts)
        res[key] = (idx, [out[r][idx] for r in sorted(out)])
    return res


def session_decodability(X, meta, head_fn, seeds=(0,), n_folds=5):
    """AUC for predicting capture year from features *within each class* (pure acquisition signal)."""
    from sklearn.metrics import roc_auc_score
    aucs = []
    for c in (0, 1):
        m = meta["label"].values == c
        s = (meta["session"].values[m] == "2025").astype(int)
        if len(np.unique(s)) < 2:
            continue
        ps = cv_predict(X[m], s, head_fn, seeds, n_folds)
        aucs.append(np.mean([roc_auc_score(s, p) for p in ps]))
    return float(np.mean(aucs))
