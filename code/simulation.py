"""Simulated forecasters with a known type of miscalibration."""

import time
import numpy as np
from scipy.stats import norm, gamma
from forecasters import TAU
from board import Lattice, board, pin_information

TYPES = ["Calibrated", "Shifted", "Too narrow", "Too wide", "Missed skewness", "Missed second peak"]


class Simulator:
    """Outcomes with a known distribution, and normal forecasts with one type of miscalibration that increases with the first input."""

    def __init__(self, kind):
        self.f = kind

    def x(self, n, rng):
        return rng.random((n, 5))

    def parts(self, X):
        return np.sin(2 * np.pi * X[:, 0]) + X[:, 1], 0.3 + 0.4 * X[:, 1], X[:, 0]

    def forecast(self, X):
        """Mean and standard deviation of the forecast."""
        m, s, a = self.parts(X)
        if self.f == "Shifted":
            m = m - 0.9 * s * a
        if self.f == "Too narrow":
            s = s * (1 - 0.55 * a)
        if self.f == "Too wide":
            s = s * (1 + 1.2 * a)
        return m, s

    def quantiles(self, X):
        m, s = self.forecast(X)
        return m[:, None] + s[:, None] * norm.ppf(TAU)

    def true_ppf(self, X, U):
        """Quantiles of the true distribution."""
        m, s, a = [v[:, None] for v in self.parts(X)]
        if self.f == "Missed skewness":
            k = 1 / (0.02 + 0.85 * a) ** 2
            return m + s * (gamma.ppf(U, k) - k) / np.sqrt(k)
        if self.f == "Missed second peak":
            d = 0.93 * a
            t = np.sqrt(1 - d**2)
            g = np.linspace(-4, 4, 1601)
            o = np.empty(U.shape)
            for i in range(len(X)):
                o[i] = np.interp(
                    U[i], 0.5 * norm.cdf((g - d[i]) / t[i]) + 0.5 * norm.cdf((g + d[i]) / t[i]), g
                )
            return m + s * o
        return m + s * norm.ppf(U)

    def true_cdf(self, X, Y):
        """True distribution function."""
        m, s, a = [v[:, None] for v in self.parts(X)]
        z = (Y - m) / s
        if self.f == "Missed skewness":
            k = 1 / (0.02 + 0.85 * a) ** 2
            return gamma.cdf(z * np.sqrt(k) + k, k)
        if self.f == "Missed second peak":
            d = 0.93 * a
            t = np.sqrt(1 - d**2)
            return 0.5 * norm.cdf((z - d) / t) + 0.5 * norm.cdf((z + d) / t)
        return norm.cdf(z)

    def slot_shares(self, X, K):
        """True shares of the slots."""
        lat = Lattice(K)
        m, s = self.forecast(X)
        C = self.true_cdf(X, m[:, None] + s[:, None] * norm.ppf(np.clip(lat.edge[:-1], 1e-300, 1)))
        return np.diff(np.column_stack([np.zeros(len(X)), C, np.ones(len(X))]), axis=1)


def expected_crps(Q, Y):
    """Expected CRPS. Y holds equally likely outcomes of the true distribution."""
    o = np.zeros(len(Q))
    for i, t in enumerate(TAU):
        e = Y - Q[:, i : i + 1]
        o += np.maximum(t * e, (t - 1) * e).mean(1)
    return 2 * o / len(TAU)


def case(kind, n, seed, methods, q=400, kw={}):
    """Expected CRPS of each method after learning from n cases."""
    import recalibration as R

    R.set_groups(None)
    W = Simulator(kind)
    rng = np.random.default_rng([seed, n, TYPES.index(kind)])
    Xa, Xb = W.x(n, rng), W.x(q, rng)
    ya = W.true_ppf(Xa, rng.random((n, 1)))[:, 0]
    Qa, Qb = W.quantiles(Xa), W.quantiles(Xb)
    Y = W.true_ppf(Xb, np.tile((np.arange(200) + 0.5) / 200, (q, 1)))
    o = []
    tq = np.sort(W.true_ppf(Xb, np.tile(TAU, (q, 1))), 1)
    base = dict(
        kind=kind,
        n=n,
        seed=seed,
        truth=expected_crps(tq, Y).mean(),
        forecast=expected_crps(Qb, Y).mean(),
    )
    for r in methods:
        t = time.time()
        Q = np.sort(R.METHODS[r](Xa, ya, Qa, Xb, Qb), 1)
        o.append(dict(base, method=r, score=expected_crps(Q, Y).mean(), t=time.time() - t))
    return o


def recovery(kind, n, seed, K=20, q=1500):
    """True and learned pins for the same new cases."""
    W = Simulator(kind)
    rng = np.random.default_rng([seed, n, 77])
    Xa, Xb = W.x(n, rng), W.x(q, rng)
    ya = W.true_ppf(Xa, rng.random((n, 1)))[:, 0]
    lat = Lattice(K)
    S = np.maximum(W.slot_shares(Xb, K), 1e-15)
    S /= S.sum(1, keepdims=True)
    P = lat.unique_board(S)
    _, V = lat.sweep(P)
    _, L, _ = board(Xa, ya, W.quantiles(Xa), Xb, W.quantiles(Xb), K=K, full=True, slots=0)
    SL, _ = lat.sweep(L)
    B = pin_information(P, V)
    return dict(
        kind=kind,
        n=n,
        true=P.astype(np.float32),
        learned=L.astype(np.float32),
        visits=V.astype(np.float32),
        slot_bits=(S * np.log2(S / lat.slot)).sum(1),
        pin_bits=B.sum(1),
        bits_by_row=np.array([B[:, lat.k == k].sum(1).mean() for k in range(K)]),
        kept=(S * np.log2(np.maximum(SL, 1e-15) / lat.slot)).sum(1),
        a=Xb[:, 0],
    )
