"""Scores, coverage and patterns of the leans for one forecaster and one data set."""

import os
import paths
import time
import pickle
import numpy as np
import warnings

warnings.filterwarnings("ignore")
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import recalibration as R
from board import (
    Lattice,
    board,
    pin_information,
    nearest_observed,
    forecast_summaries,
)
from forecasters import TAU

K = 20
LAT = Lattice(K)


def pattern_coefficients(pin, visits=None):
    """Coefficients of the four patterns: shift, width, skewness and tails."""
    z = LAT.z
    w = np.sqrt(LAT.visit)
    M = np.column_stack([np.ones_like(z), z, z**2, z**3])
    q, _ = np.linalg.qr(M * w[:, None])
    q *= np.sign((q * (M * w[:, None])).sum(0))
    L = np.log(np.clip(pin, 1e-6, 1) / np.clip(1 - pin, 1e-6, 1))
    return (L * w) @ q


def scores(Q, y, cl):
    """CRPS, tail score, coverage, interval score and local coverage error. cl holds the groups of similar test cases."""
    e = y[:, None] - Q
    pb = np.maximum(TAU * e, (TAU - 1) * e)

    def in_(a, b):
        return (y >= Q[:, a]) & (y <= Q[:, b])

    c90 = in_(4, 94)
    t = (TAU <= 0.05001) | (TAU >= 0.94999)
    wd = Q[:, 94] - Q[:, 4]
    return dict(
        crps=2 * pb.mean(),
        tail=2 * pb[:, t].mean(),
        c50=in_(24, 74).mean(),
        c80=in_(9, 89).mean(),
        c90=c90.mean(),
        c98=in_(0, 98).mean(),
        width=wd.mean(),
        interval=np.mean(wd + 20 * np.maximum(Q[:, 4] - y, 0) + 20 * np.maximum(y - Q[:, 94], 0)),
        local=np.mean([abs(c90[cl == j].mean() - 0.9) for j in np.unique(cl)]),
    )


def evaluate(name, seed, base, which=None, extra={}, keep_board=True, suffix=""):
    """Scores of the recalibration methods for one forecaster and one data set. extra holds variants of the board."""
    D = pickle.load(open(os.path.join(paths.CACHE, f"{name}_{seed}{suffix}.pkl"), "rb"))
    if base not in D["Q"]:
        return [], None
    R.set_groups(None)
    Xa, ya, Xb, yb = D["Xa"], D["ya"], D["Xb"], D["yb"]
    Qa, Qb = [np.sort(q.astype(float), 1) for q in D["Q"][base]]
    z = (
        StandardScaler()
        .fit(np.column_stack([Xa, forecast_summaries(Qa)]))
        .transform(np.column_stack([Xb, forecast_summaries(Qb)]))
    )
    cl = KMeans(10 if len(yb) >= 1000 else 5, n_init=3, random_state=0).fit_predict(
        np.clip(z, -6, 6)
    )
    out = []
    an = None
    for r in list(which or R.METHODS) + list(extra):
        t = time.time()
        try:
            if r == "Galton board":
                Q, pin, h = board(Xa, ya, Qa, Xb, Qb, full=True)
                t = time.time() - t
                if keep_board:
                    S, V = LAT.sweep(pin)
                    B = pin_information(pin, V)
                    an = dict(
                        data_set=name,
                        forecaster=base,
                        lean=(pin - 0.5).mean(0),
                        lean_abs=np.abs(pin - 0.5).mean(0),
                        bits_pin=B.mean(0),
                        bits=B.sum(1).astype(np.float32),
                        coefficients=pattern_coefficients(pin).astype(np.float32),
                        slots=S.mean(0),
                        scale=np.array(h),
                        visits=V.mean(0),
                    )
            elif r in extra:
                Q = board(Xa, ya, Qa, Xb, Qb, **extra[r])
                t = time.time() - t
            else:
                Q = R.METHODS[r](Xa, ya, Qa, Xb, Qb)
                Q = Q if r == "Original forecast" else nearest_observed(np.sort(Q, 1), ya)
                t = time.time() - t
            out.append(
                dict(
                    data_set=name,
                    seed=seed,
                    forecaster=base,
                    method=r,
                    time=t,
                    **scores(np.sort(Q, 1), yb, cl),
                )
            )
        except Exception as e:
            print("ERROR", name, base, r, repr(e)[:200], flush=True)
            out.append(
                dict(data_set=name, seed=seed, forecaster=base, method=r, time=np.nan, crps=np.nan)
            )
    return out, an
