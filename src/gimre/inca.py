"""NCA feature weighting (MATLAB fsnca-style, classification loss) and INCA selection, on GPU.

fsnca objective (minimised):  f(w) = 1/n sum_i sum_j p_ij * [y_i != y_j] + lambda * sum_r w_r^2
  p_ij = softmax_j(-D_w(x_i, x_j) / sigma),  D_w = sum_r w_r^2 |x_ir - x_jr|  (city block), j != i
Defaults follow MATLAB (lambda = 1/n, w init = 1, mini-batch SGD). One deviation: with
36,864 features and sigma = 1 the kernel is a hard nearest-neighbour and every gradient
is ~0, so sigma is calibrated at w = 1 to give each point a perplexity of ~20 neighbours.

INCA: rank features by NCA weight, evaluate the top-k subsets for k = 100..1000 (step 1)
with a 1-NN Manhattan classifier under 5-fold CV, keep the k with the lowest error.
"""
import numpy as np, torch


def minmax(X, ref=None):
    ref = X if ref is None else ref
    lo, hi = ref.min(0), ref.max(0)
    return np.clip((X - lo) / np.where(hi > lo, hi - lo, 1), 0, 1) if ref is not X else (X - lo) / np.where(hi > lo, hi - lo, 1)


def _l1_rows(Xb, X, wsq, chunk):
    """D[b, j] = sum_r wsq_r |Xb_br - X_jr|, chunked over features."""
    D = torch.zeros(Xb.shape[0], X.shape[0], device=X.device)
    for s in range(0, X.shape[1], chunk):
        A = (Xb[:, None, s:s + chunk] - X[None, :, s:s + chunk]).abs_()
        D += A @ wsq[s:s + chunk]
    return D


def _calibrate_sigma(X, y_dummy, perp=20.0, chunk=1024, nsample=128, seed=0):
    g = torch.Generator(device="cpu").manual_seed(seed)
    idx = torch.randperm(X.shape[0], generator=g)[:nsample].to(X.device)
    D = _l1_rows(X[idx], X, torch.ones(X.shape[1], device=X.device), chunk)
    D[torch.arange(len(idx)), idx] = float("inf")
    lo, hi = 1e-3, 1e6
    for _ in range(60):
        s = (lo * hi) ** 0.5
        P = torch.softmax(-D / s, 1)
        H = -(P * torch.log(P.clamp_min(1e-30))).sum(1)
        if torch.exp(H).mean() > perp: hi = s
        else: lo = s
    return s


def nca_weights(X, y, lam=None, epochs=10, batch=32, lr=None, chunk=512, seed=0, verbose=False, opt="sgd"):
    """X: min-max normalised (n, d) numpy array. Returns feature weights w (d,)."""
    dev = "cuda"
    torch.manual_seed(seed)
    X = torch.as_tensor(X, dtype=torch.float32, device=dev)
    y = torch.as_tensor(y, device=dev)
    n, d = X.shape
    lam = 1.0 / n if lam is None else lam
    sigma = _calibrate_sigma(X, y, seed=seed)
    w = torch.ones(d, device=dev, requires_grad=False)
    m = torch.zeros(d, device=dev); v = torch.zeros(d, device=dev); t = 0   # Adam state
    rng = np.random.default_rng(seed)
    for ep in range(epochs):
        perm = rng.permutation(n); tot = 0.0
        for s in range(0, n, batch):
            bi = torch.as_tensor(perm[s:s + batch], device=dev)
            Xb, yb = X[bi], y[bi]
            wsq = w * w
            D = _l1_rows(Xb, X, wsq, chunk) / sigma
            D[torch.arange(len(bi)), bi] = float("inf")
            P = torch.softmax(-D, 1)
            L = (yb[:, None] != y[None, :]).float()
            f = (P * L).sum(1, keepdim=True)
            tot += f.sum().item()
            G = -(P * (L - f)) / (len(bi) * sigma)          # d f_mean / d D_raw
            grad = torch.empty(d, device=dev)
            for c in range(0, d, chunk):
                A = (Xb[:, None, c:c + chunk] - X[None, :, c:c + chunk]).abs_()
                grad[c:c + chunk] = torch.einsum("ij,ijr->r", G, A)
            grad = 2 * w * grad + 2 * lam * w
            t += 1
            if opt == "adam":
                m = 0.9 * m + 0.1 * grad; v = 0.999 * v + 0.001 * grad * grad
                w = w - lr * (m / (1 - 0.9 ** t)) / ((v / (1 - 0.999 ** t)).sqrt() + 1e-8)
            else:  # plain SGD with momentum; lr auto-set so the first step moves the largest weight by 0.05
                if lr is None: lr = 0.05 / grad.abs().max().item()
                m = 0.9 * m + grad
                w = w - lr * m
        if verbose:
            print(f"  nca epoch {ep+1}: loo-loss {tot/n:.4f}", flush=True)
    return w.abs().cpu().numpy()


def inca_select(X, y, w, kmin=100, kmax=1000, folds=5, seed=0):
    """Iteratively add features in weight order; 1-NN (Manhattan) 5-fold CV error per subset."""
    dev = "cuda"
    order = np.argsort(-w)[:kmax]
    Xt = torch.as_tensor(X[:, order], dtype=torch.float32, device=dev)
    yt = torch.as_tensor(y, device=dev)
    n = len(y)
    rng = np.random.default_rng(seed)
    fold = np.empty(n, int)
    for c in np.unique(y):                       # stratified fold assignment
        idx = rng.permutation(np.where(y == c)[0]); fold[idx] = np.arange(len(idx)) % folds
    fold = torch.as_tensor(fold, device=dev)
    mask = fold[:, None] == fold[None, :]        # same fold -> can't be a neighbour (test vs test / own fold)
    D = torch.zeros(n, n, device=dev)
    errs = []
    for k in range(kmax):
        D += (Xt[:, None, k] - Xt[None, :, k]).abs()
        if k + 1 >= kmin:
            nn = D.masked_fill(mask, float("inf")).argmin(1)
            errs.append((yt[nn] != yt).float().mean().item())
    errs = np.array(errs)
    best = int(np.argmin(errs)) + kmin
    return order[:best], errs
