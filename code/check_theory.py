"""Numerical check of the statements on the board. Prints the largest error of each statement."""

import numpy as np
from scipy.stats import hypergeom, norm, kstest
from board import Lattice, pin_information, recast, pit_interval, read_at, extend
from forecasters import TAU

rng = np.random.default_rng(0)
K = 20
lat = Lattice(K)
m = len(lat.k)


def say(n, v):
    return print(f"{n:<78s}{v:.2e}")


Q = np.sort(
    rng.gamma(2, 1, (200, 1))
    + rng.gamma(2, 1, (200, 1)) * norm.ppf(TAU)
    + 0.3 * rng.gamma(2, 1, (200, 1)) * norm.ppf(TAU) ** 2 * 0.2,
    1,
)
S, V = lat.sweep(np.full((200, m), 0.5))
say("1 slots of the fair board minus binomial shares", np.abs(S - lat.slot).max())
say(
    "1 quantiles read from the fair board minus the forecast",
    np.abs(recast(Q, lat.edge[:-1], np.cumsum(S, 1)[:, :-1]) - Q).max(),
)
T = rng.dirichlet(np.full(K + 1, 0.4), 500) + 1e-6
T /= T.sum(1, keepdims=True)
P = lat.unique_board(T)
S, V = lat.sweep(P)
say("2 slots of the unique board minus the given shares", np.abs(S - T).max())
J = np.arange(K + 1)
e = 0
for a, (k, j) in enumerate(zip(lat.k, lat.j)):
    w = T * hypergeom.pmf(j, K, J, k)[None]
    e = max(e, np.abs((w * ((J - j) / (K - k))).sum(1) / w.sum(1) - P[:, a]).max())
say("3 mean of (J-j)/(K-k) over the examples that meet a pin minus the pin", e)


def kl(a, b):
    return (a * np.log2(a / b)).sum(1)


say(
    "4 information in the pins minus information in the slots",
    np.abs(pin_information(P, V).sum(1) - kl(T, lat.slot)).max(),
)
B = np.clip(P + rng.normal(0, 0.12, P.shape), 0.02, 0.98)
SB, _ = lat.sweep(B)
path = (V * (P * np.log2(P / B) + (1 - P) * np.log2((1 - P) / (1 - B)))).sum(1)
gap = path - kl(T, SB)
say("5 divergence of the pins minus divergence of the slots, smallest value", gap.min())
print(
    f"  mean divergence of the pins {path.mean():.3f} bits, mean divergence of the slots {kl(T,SB).mean():.3f} bits"
)
R = np.repeat(Q[:50], 400, 0)
y = read_at(norm.ppf(rng.random(len(R)))[:, None], extend(R))[:, 0]
lo, hi = pit_interval(R, y)
print(
    f"6 PIT values of outcomes from the forecast: Kolmogorov-Smirnov p = {kstest((lo+hi)/2,'uniform').pvalue:.2f}"
)
