"""Influenza forecasts of the FluSight project: inputs of the cases and weighted interval scores."""

import os
import paths
import numpy as np
import pandas as pd
from forecasters import spread
from board import read_at, extend
from scipy.stats import norm


def season_of(d):
    return int(d[:4]) - (int(d[5:7]) < 8)


_C = {}


def hub():
    """Forecasts, admissions and earlier versions of the admissions."""
    if _C:
        return _C
    z = np.load(os.path.join(paths.DATA, "flusight.npz"))
    L = pd.read_csv(os.path.join(paths.DATA, "flusight_locations.csv"), dtype=str)
    pop = dict(zip(L.location, L.population.astype(float)))
    truth = {k: v for k, v in zip(zip(z["t_loc"], z["t_date"]), z["t_val"]) if np.isfinite(v)}
    vint = {}
    for a, l, d, v in zip(z["v_asof"], z["v_loc"], z["v_date"], z["v_val"]):
        vint.setdefault((a, l), {})[d] = v
    _C.update(
        lv=z["levels"],
        Q=z["Q"].astype(float),
        team=z["team"],
        ref=z["ref"],
        loc=z["loc"],
        h=z["h"].astype(int),
        truth=truth,
        vint=vint,
        asof=np.array(sorted(set(z["v_asof"]))),
        pop=pop,
        season=np.array([season_of(d) for d in z["ref"]]),
        names=dict(zip(L.location, L.location_name)),
    )
    return _C


def rows(team):
    """Cases of one forecasting system. All inputs were available on the date of the forecast."""
    H = hub()
    m = np.where(H["team"] == team)[0]
    X = []
    y = []
    keep = []
    for i in m:
        r, l, h = str(H["ref"][i]), str(H["loc"][i]), int(H["h"][i])
        R = pd.Timestamp(r)
        t = str((R + pd.Timedelta(weeks=h)).date())
        v = H["truth"].get((l, t))
        p = H["pop"].get(l)
        if v is None or p is None:
            continue
        a = H["asof"][H["asof"] <= str((R - pd.Timedelta(weeks=1)).date())]
        w = H["vint"].get((str(a[-1]), l), {}) if len(a) else {}
        o = [w.get(str((R - pd.Timedelta(weeks=j)).date()), np.nan) for j in (1, 2, 3)]
        c = np.log(p / 1e5)
        g = [np.log1p(q) - c for q in o]
        start = pd.Timestamp(year=int(H["season"][i]), month=10, day=1)
        X.append([h, np.log(p), (R - start).days / 7.0, g[0], g[0] - g[1], g[1] - g[2]])
        y.append(v)
        keep.append(i)
    keep = np.array(keep)
    X = np.array(X, float)
    y = np.array(y)
    c = np.log(np.array([H["pop"][str(l)] for l in H["loc"][keep]]) / 1e5)
    Q23 = np.sort(np.maximum(H["Q"][keep], 0), 1)
    L23 = np.log1p(Q23) - c[:, None]
    X[:, 3:] = np.where(np.isfinite(X[:, 3:]), X[:, 3:], 0)
    med = L23[:, 11]
    X = np.column_stack([X, med - X[:, 3]])
    return dict(
        X=X,
        y=y,
        ly=np.log1p(y) - c,
        Q23=Q23,
        L99=np.sort(spread(L23, H["lv"]), 1),
        c=c,
        ref=H["ref"][keep],
        loc=H["loc"][keep],
        h=H["h"][keep],
        season=H["season"][keep],
    )


def to23(L99, c):
    """The 23 quantiles of the admissions, limited to values between 0 and the population."""
    lv = hub()["lv"]
    Q = read_at(np.tile(norm.ppf(lv), (len(L99), 1)), extend(L99))
    pop = 1e5 * np.exp(c)[:, None]
    return np.minimum(np.maximum(np.expm1(np.minimum(Q + c[:, None], 30)), 0), pop)


def wis(Q23, y):
    """Weighted interval score."""
    lv = hub()["lv"]
    e = y[:, None] - Q23
    return 2 * np.mean(np.maximum(lv * e, (lv - 1) * e), 1)


def log_wis(Q23, y):
    """Weighted interval score for the logarithm of the admissions."""
    return wis(np.log1p(Q23), np.log1p(y))
