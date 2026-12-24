"""The learned Galton board.

A forecast is given by 99 quantiles at the probabilities 1% to 99%. The function board() learns the
leans of the pins from past forecasts and outcomes and returns the recalibrated forecasts of new
cases.
"""

import paths
import numpy as np
import lightgbm as lgb
from scipy.stats import binom, norm
from scipy.special import expit, logit
from forecasters import TAU

EPS = 1e-12
NORMAL = norm.ppf(TAU)
TAIL = np.array([2.8, 3.4, 4.0, 4.8, 5.5])
KNOTS = np.r_[-TAIL[::-1], NORMAL, TAIL]


def extend(Q):
    """Values of the forecast at the knots on the normal scale, with normal tails beyond the 1% and 99% quantiles."""
    Q = np.sort(Q, 1)
    s = Q[:, 83] - Q[:, 15] + EPS
    lo = np.maximum(Q[:, 49] - Q[:, 15], 1e-2 * s) / NORMAL[83]
    hi = np.maximum(Q[:, 83] - Q[:, 49], 1e-2 * s) / NORMAL[83]
    t = TAIL - NORMAL[98]
    return np.column_stack([Q[:, :1] - lo[:, None] * t[::-1], Q, Q[:, -1:] + hi[:, None] * t])


def pit_interval(Q, y):
    """Interval of the PIT value of y. The interval has a positive length when the forecast assigns a positive probability to y."""
    E = extend(Q)
    m = len(KNOTS)
    n = len(y)
    e = 1e-5 * (1 + np.abs(y))
    a = (E < (y - e)[:, None]).sum(1)
    b = (E <= (y + e)[:, None]).sum(1)
    i = np.arange(n)
    j = np.clip(a, 1, m - 1)
    w = E[i, j] - E[i, j - 1]
    z = KNOTS[j - 1] + (KNOTS[j] - KNOTS[j - 1]) * np.clip(
        (y - E[i, j - 1]) / np.where(w > 0, w, 1), 0, 1
    )
    lo = z.copy()
    hi = z.copy()
    at = (b - a > 1) & (a > 0) & (b < m)
    lo[at] = KNOTS[a[at] - 1]
    hi[at] = KNOTS[b[at] - 1]
    one = b - a == 1
    lo[one] = hi[one] = KNOTS[a[one]]
    return norm.cdf(lo), norm.cdf(hi)


def read_at(Z, E):
    """Values of the forecast at the normal scores Z, for each case."""
    j = np.clip(np.searchsorted(KNOTS, Z.ravel(), side="right").reshape(Z.shape), 1, len(KNOTS) - 1)
    r = np.arange(len(Z))[:, None]
    w = np.clip((Z - KNOTS[j - 1]) / (KNOTS[j] - KNOTS[j - 1]), 0, 1)
    return E[r, j - 1] * (1 - w) + E[r, j] * w


def recast(Q, edges, G):
    """Quantiles of the recalibrated forecast. G holds the corrected probabilities at the stated probabilities in edges."""
    E = extend(Q)
    ze = norm.ppf(np.clip(edges, 1e-14, 1 - 1e-14))
    Z = np.empty((len(Q), 99))
    G = np.broadcast_to(G, (len(Q), len(edges)))
    zg = norm.ppf(np.clip(np.maximum.accumulate(G, 1), 1e-14, 1 - 1e-14)) + 1e-9 * np.arange(
        len(edges)
    )
    for i in range(len(Q)):
        Z[i] = np.interp(NORMAL, zg[i], ze)
        l = NORMAL < zg[i, 0]
        u = NORMAL > zg[i, -1]
        Z[i, l] = NORMAL[l] - zg[i, 0] + ze[0]
        Z[i, u] = NORMAL[u] - zg[i, -1] + ze[-1]
    return read_at(Z, E)


def forecast_summaries(Q):
    """Median, width, skewness and relative width of the tails of the forecast."""
    m = Q[:, 49]
    s = Q[:, 83] - Q[:, 15] + EPS
    return np.column_stack([m, s, (Q[:, 83] + Q[:, 15] - 2 * m) / s, (Q[:, 94] - Q[:, 4]) / s])


class Lattice:
    """Pins and slots of a board with K rows."""

    def __init__(self, K):
        self.K = K
        self.k = np.concatenate([np.full(k + 1, k) for k in range(K)])
        self.j = np.concatenate([np.arange(k + 1) for k in range(K)])
        self.z = (2 * self.j - self.k) / np.sqrt(K)
        self.edge = binom.cdf(np.arange(K + 1), K, 0.5)
        self.edge[-1] = 1.0
        self.slot = binom.pmf(np.arange(K + 1), K, 0.5)
        self.visit = binom.pmf(self.j, self.k, 0.5)

    def index(self, k, j):
        """Number of the pin in row k and position j."""
        return k * (k + 1) // 2 + j

    def sweep(self, P):
        """Shares of the slots and shares of the beads that meet each pin."""
        K = self.K
        n = len(P)
        R = np.zeros((n, K + 2))
        R[:, 0] = 1
        V = np.empty_like(P)
        z = 0
        for k in range(K):
            a = P[:, z : z + k + 1]
            V[:, z : z + k + 1] = R[:, : k + 1]
            z += k + 1
            T = np.zeros_like(R)
            T[:, : k + 1] += R[:, : k + 1] * (1 - a)
            T[:, 1 : k + 2] += R[:, : k + 1] * a
            R = T
        return R[:, : K + 1], V

    def unique_board(self, S):
        """Board with the slot shares S on which all paths to a slot are equally likely."""
        K = self.K
        h = S / self.slot
        out = np.empty((len(S), len(self.k)))
        for k in range(K - 1, -1, -1):
            up = 0.5 * (h[:, :-1] + h[:, 1:])
            i = self.index(k, 0)
            out[:, i : i + k + 1] = 0.5 * h[:, 1:] / np.maximum(up, 1e-300)
            h = up
        return out


def pin_information(pin, visits):
    """Information of each pin in bits."""
    p = np.clip(pin, EPS, 1 - EPS)
    return visits * (p * np.log2(2 * p) + (1 - p) * np.log2(2 * (1 - p)))


def pin_inputs(X, Q, lat, rows, pins, height=True, summaries=False):
    """Inputs of the trees: inputs of the case, row, position, standardized position and pin height."""
    f = (
        [X[rows]]
        + ([forecast_summaries(Q)[rows]] if summaries else [])
        + [lat.k[pins], lat.j[pins], lat.z[pins] * np.sqrt(lat.K / (lat.k[pins] + 1.0))]
    )
    if height:
        E = extend(Q)
        H = read_at(np.tile(lat.z, (len(Q), 1)), E)
        h = H[rows, pins]
        s = forecast_summaries(Q)
        rel = (h - s[rows, 0]) / s[rows, 1]
        f += [h] if height == "value" else [rel] if height == "relative" else [h, rel]
    return np.column_stack(f)


WEEK_GAP = 3


def holdout(n, rng, groups=None, val=0.25):
    """Random division of the record, or a contiguous block of weeks with a distance of 3 weeks from the other weeks."""
    if groups is None:
        p = rng.permutation(n)
        return p[int(n * val) :], p[: int(n * val)]
    g = np.unique(groups)
    w = max(1, int(round(len(g) * val)))
    a = rng.integers(0, len(g))
    i = np.searchsorted(g, groups)
    d = (i - a) % len(g)
    v = d < w
    gap = (d >= w) & (d < w + WEEK_GAP) | (d >= len(g) - WEEK_GAP)
    return np.where(~v & ~gap)[0], np.where(v)[0]


def fit_pins(
    Xa,
    Qa,
    lo,
    hi,
    new,
    K,
    seed,
    examples=None,
    lr=0.1,
    leaves=16,
    min_rows=8,
    l2=2.0,
    cols=1.0,
    height=True,
    rounds=400,
    groups=None,
    common=True,
    prior=60.0,
    summaries=False,
    simulated_turns=False,
):
    """Common lean and case lean of all pins for one division of the record."""
    lat = Lattice(K)
    rng = np.random.default_rng(seed)
    n = len(Xa)
    tr, va = holdout(n, rng, groups)
    examples = examples or int(np.clip(30000 // n, 4, 20))

    def drop(ii):
        """Training examples: a random row, a pin on a possible path to the slot, and the fractional target."""
        ii = np.repeat(ii, examples)
        J = np.minimum(
            np.searchsorted(lat.edge, lo[ii] + (hi[ii] - lo[ii]) * rng.random(len(ii))), K
        )
        k = rng.integers(0, K, len(ii))
        j = np.where(k > 0, rng.hypergeometric(J, K - J, np.maximum(k, 1)), 0)
        p = lat.index(k, j)
        t = (J - j) / (K - k)
        if simulated_turns:
            t = (rng.random(len(t)) < t) * 1.0
        return pin_inputs(Xa, Qa, lat, ii, p, height, summaries), t, p

    if common:
        # common lean from the slot counts, combined with the shares of the fair board
        c = np.zeros(K + 1)
        for _ in range(10):
            c += (
                np.bincount(
                    np.minimum(
                        np.searchsorted(lat.edge, lo[tr] + (hi[tr] - lo[tr]) * rng.random(len(tr))),
                        K,
                    ),
                    minlength=K + 1,
                )
                / 10
            )
        C = logit(
            np.clip(
                lat.unique_board(((c + prior * lat.slot) / (len(tr) + prior))[None]), 1e-6, 1 - 1e-6
            )
        )[0]
    else:
        C = np.zeros(len(lat.k))

    # case lean: boosted trees with the cross-entropy loss, added to the common lean
    (A, t, pa), (V, v, pv) = drop(tr), drop(va)
    d = lgb.Dataset(A, t, init_score=C[pa])
    g = lgb.train(
        dict(
            objective="cross_entropy",
            learning_rate=lr,
            num_leaves=leaves,
            min_child_samples=min_rows * examples // 2,
            subsample=0.6,
            subsample_freq=1,
            colsample_bytree=cols,
            lambda_l2=l2,
            verbose=-1,
            num_threads=1,
            seed=seed,
            boost_from_average=False,
        ),
        d,
        rounds,
        valid_sets=[lgb.Dataset(V, v, reference=d, init_score=C[pv])],
        callbacks=[lgb.early_stopping(25, verbose=False)],
    )
    return (
        lat,
        C,
        g.predict(new, raw_score=True, num_threads=1).reshape(-1, len(lat.k)),
        (C[pv], g.predict(V, raw_score=True, num_threads=1), v),
        g,
    )


GRID = np.arange(0, 1.525, 0.05)


def scale_factors(losses):
    """Two factors for the common lean and the case lean (variant with rescaled leans)."""
    x = [np.concatenate(z) for z in zip(*losses)]

    def loss(z):
        return np.mean(np.logaddexp(0, z) - x[2] * z)

    a = b = 1.0
    for _ in range(4):
        b = GRID[np.argmin([loss(a * x[0] + g * x[1]) for g in GRID])]
        a = GRID[np.argmin([loss(g * x[0] + b * x[1]) for g in GRID])]
    return a, b


def nearest_observed(Q, y, slots=30):
    """Nearest observed value for outcomes with few different values."""
    s = np.unique(y)
    return (
        s[np.clip(np.searchsorted((s[1:] + s[:-1]) / 2, Q), 0, len(s) - 1)]
        if len(s) <= slots
        else Q
    )


def board(
    Xa, ya, Qa, Xb, Qb, K=20, models=8, slots=30, full=False, rescale=False, local=True, **kw
):
    """Recalibrated forecasts of the new cases (Xb, Qb), learned from the record (Xa, ya, Qa). With full=True, the function also returns the probabilities of a right turn."""
    Qa, Qb = np.sort(Qa, 1), np.sort(Qb, 1)
    lo, hi = pit_interval(Qa, ya)
    Ks = [K] * models if np.isscalar(K) else list(K)
    L = {}
    q = len(Xb)
    new = {
        k: pin_inputs(
            Xb,
            Qb,
            Lattice(k),
            np.repeat(np.arange(q), k * (k + 1) // 2),
            np.tile(np.arange(k * (k + 1) // 2), q),
            kw.get("height", True),
            kw.get("summaries", False),
        )
        for k in set(Ks)
    }
    fits = [fit_pins(Xa, Qa, lo, hi, new[k], k, b, **kw) for b, k in enumerate(Ks)]
    a, b = scale_factors([f[3] for f in fits]) if rescale else (1.0, 1.0)
    if not local:
        b = 0.0
    for k, f in zip(Ks, fits):
        L.setdefault(k, []).append(a * f[1] + b * f[2])
    hs = (a, b)
    # shares of the slots and recalibrated quantiles
    fine = np.unique(np.concatenate([Lattice(k).edge[:-1] for k in L]))
    zf = norm.ppf(fine)
    G = 0
    pin = None
    for k, l in L.items():
        lat = Lattice(k)
        pin = expit(np.mean(l, 0))
        S, _ = lat.sweep(pin)
        c = np.cumsum(S, 1)
        c = np.clip(c[:, :-1] / c[:, -1:], 1e-14, 1 - 1e-14)
        if len(L) == 1:
            G = c
        else:
            zc, ze = norm.ppf(c), norm.ppf(lat.edge[:-1])
            G = G + len(l) / len(Ks) * norm.cdf(
                np.stack(
                    [
                        np.interp(zf, ze, zc[i])
                        + np.minimum(zf - ze[0], 0)
                        + np.maximum(zf - ze[-1], 0)
                        for i in range(len(zc))
                    ]
                )
            )
    Q = recast(Qb, fine, G)
    Q = nearest_observed(Q, ya, slots) if slots else Q
    return (Q, pin, hs) if full else Q
