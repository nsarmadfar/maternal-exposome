"""Statistics shared by the association and mixture steps."""
import numpy as np
import statsmodels.api as sm


def bh_fdr(p):
    """Benjamini-Hochberg adjusted p-values (q-values)."""
    p = np.asarray(p, dtype=float)
    q = np.full_like(p, np.nan)
    ok = ~np.isnan(p)
    order = np.argsort(p[ok])
    ranked = p[ok][order] * ok.sum() / np.arange(1, ok.sum() + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty_like(ranked)
    out[order] = np.minimum(ranked, 1)
    q[ok] = out
    return q


def conditional_logit(y, X, groups, max_iter=50, tol=1e-8):
    """Conditional logistic regression for matched sets (one case per set).

    Each matched set gets its own intercept that is conditioned away, so
    anything the sets were matched on (cohort, sex, birth year) cannot
    confound the result. The likelihood of a set is the probability that the
    case, and not one of its controls, is the one that became a case:
    exp(x_case b) / sum over the set of exp(x_j b). Fitted by Newton-Raphson.
    statsmodels has ConditionalLogit, but it was far too slow for thousands
    of features, and with one case per set the maths is short enough to
    write out. Returns coefficients and their covariance matrix.
    """
    X = np.asarray(X, dtype=float)
    if X.ndim == 1:
        X = X[:, None]
    y = np.asarray(y)
    # Pad every set to the same size so everything is one array operation.
    _, set_index = np.unique(groups, return_inverse=True)
    n_sets = set_index.max() + 1
    size = np.bincount(set_index).max()
    slot = np.zeros(len(y), dtype=int)
    seen = np.zeros(n_sets, dtype=int)
    for i, s in enumerate(set_index):
        slot[i] = seen[s]
        seen[s] += 1
    data = np.zeros((n_sets, size, X.shape[1]))
    mask = np.zeros((n_sets, size), dtype=bool)
    data[set_index, slot] = X
    mask[set_index, slot] = True
    case_x = np.zeros((n_sets, X.shape[1]))
    np.add.at(case_x, set_index[y == 1], X[y == 1])

    beta = np.zeros(X.shape[1])
    for _ in range(max_iter):
        eta = np.where(mask, data @ beta, -np.inf)
        eta -= eta.max(axis=1, keepdims=True)
        w = np.exp(eta)
        w /= w.sum(axis=1, keepdims=True)
        mean_x = np.einsum("sk,skp->sp", w, data)
        grad = (case_x - mean_x).sum(axis=0)
        second = np.einsum("sk,skp,skq->pq", w, data, data)
        hess = second - mean_x.T @ mean_x
        step = np.linalg.solve(hess, grad)
        beta += step
        if np.max(np.abs(step)) < tol:
            break
    return beta, np.linalg.inv(hess)


def linear_model(y, X):
    """Ordinary least squares with an intercept. Returns coefficients
    (intercept dropped) and their covariance matrix."""
    fit = sm.OLS(y, sm.add_constant(X, has_constant="add")).fit()
    return np.asarray(fit.params)[1:], np.asarray(fit.cov_params())[1:, 1:]


def quantize(x, q):
    """Score 0 .. q-1 by quantile. Ties (for example all the values filled in
    below the detection limit) get the same score."""
    ranks = (np.argsort(np.argsort(x, kind="stable"), kind="stable") + 0.5) / len(x)
    # average rank within ties, so tied values share a quantile
    _, inverse = np.unique(x, return_inverse=True)
    mean_rank = np.bincount(inverse, ranks) / np.bincount(inverse)
    return np.minimum(np.floor(mean_rank[inverse] * q), q - 1)


def qgcomp(fit_fn, exposures, covariates, q):
    """Quantile g-computation (Keil et al. 2020), the version without bootstrap.

    All exposures in the mixture are turned into quantile scores and put in
    one model together with the covariates. The sum of their coefficients,
    psi, is the effect of raising every exposure in the mixture by one
    quantile at the same time. Each exposure's weight is its share of the
    positive (or negative) part of psi, so the positive weights add up to 1
    and so do the negative ones.
    """
    scores = np.column_stack([quantize(exposures[:, k], q) for k in range(exposures.shape[1])])
    X = np.column_stack([scores, covariates]) if covariates is not None else scores
    beta, cov = fit_fn(X)
    k = exposures.shape[1]
    b, V = beta[:k], cov[:k, :k]
    psi = b.sum()
    se = float(np.sqrt(np.ones(k) @ V @ np.ones(k)))
    pos, neg = b.clip(min=0), b.clip(max=0)
    weights = np.where(b >= 0, pos / pos.sum() if pos.sum() > 0 else 0, neg / neg.sum() if neg.sum() < 0 else 0)
    return psi, se, b, weights
