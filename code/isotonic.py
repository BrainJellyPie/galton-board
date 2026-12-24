"""Isotonic distributional regression with one input (Henzi, Ziegel and Gneiting 2021)."""

import numpy as np
from sklearn.isotonic import isotonic_regression


def idr_cdf(x, y):
    """Distribution functions of the outcome at the observed values of x."""
    o = np.argsort(x, kind="stable")
    x, y = x[o], y[o]
    ux, s, c = np.unique(x, return_index=True, return_counts=True)
    t = np.unique(y)
    g = np.repeat(np.arange(len(ux)), c)
    F = np.empty((len(ux), len(t)))
    for i, v in enumerate(t):
        F[:, i] = isotonic_regression(
            np.bincount(g, (y <= v) * 1.0, len(ux)) / c,
            sample_weight=c.astype(float),
            increasing=False,
        )
    return ux, t, np.clip(np.maximum.accumulate(F, 1), 0, 1)


def idr_quantiles(x, y, xb, tau):
    """Quantiles of the outcome for the new values xb."""
    ux, t, F = idr_cdf(x, y)
    j = np.clip(np.searchsorted(ux, xb), 1, len(ux) - 1)
    w = np.clip((xb - ux[j - 1]) / (ux[j] - ux[j - 1]), 0, 1)[:, None]
    G = F[j - 1] * (1 - w) + F[j] * w
    G[:, -1] = 1
    return np.stack(
        [t[np.minimum(np.searchsorted(G[i], tau - 1e-12), len(t) - 1)] for i in range(len(xb))]
    )
