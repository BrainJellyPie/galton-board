"""The recalibration methods for comparison.

Every method has the arguments (Xa, ya, Qa, Xb, Qb): inputs, outcomes and forecasts of the record,
and inputs and forecasts of the new cases. The result is the recalibrated forecast of the new cases
at 99 quantiles.
"""

import paths
import warnings

warnings.filterwarnings("ignore")
import logging

logging.disable(logging.WARNING)
import numpy as np
import lightgbm as lgb
from scipy.stats import norm
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from forecasters import TAU
from board import (
    board,
    holdout,
    extend,
    pit_interval,
    forecast_summaries,
    read_at,
    recast,
)

GR = np.arange(1, 40) / 40.0
MODELS = 8
BST = dict(
    learning_rate=0.05,
    num_leaves=16,
    min_child_samples=12,
    subsample=0.7,
    subsample_freq=1,
    colsample_bytree=0.7,
    reg_lambda=5,
    verbose=-1,
    num_threads=1,
)


def draw_pit(lo, hi, seed=0):
    """PIT values, drawn uniformly from the interval of each case."""
    return lo + (hi - lo) * np.random.default_rng(seed).random(len(lo))


SUMMARIES = True


def with_summaries(f, s):
    """Method with (s=True) or without (s=False) the four forecast summaries as additional inputs."""

    def g(*a, **k):
        global SUMMARIES
        old = SUMMARIES
        SUMMARIES = s
        try:
            return f(*a, **k)
        finally:
            SUMMARIES = old

    return g


def inputs(Xa, Qa, Xb, Qb):
    """Inputs of a learned method."""
    return (
        (
            np.column_stack([Xa, forecast_summaries(Qa)]),
            np.column_stack([Xb, forecast_summaries(Qb)]),
        )
        if SUMMARIES
        else (Xa, Xb)
    )


GROUPS = None


def set_groups(g):
    """Weeks of the cases in the record, for influenza forecasts."""
    global GROUPS
    GROUPS = g


def folds(n, b):
    """Division of the record for model b."""
    return holdout(n, np.random.default_rng(100 + b), GROUPS)


def stop(r=25):
    return [lgb.early_stopping(r, verbose=False)]


def apply_correction(Qb, U, G):
    """Recalibrated forecast for the corrected probabilities G at the stated probabilities U."""
    return recast(Qb, U, G)


def gauss(Q):
    """Mean and standard deviation of a normal distribution with the same median and width."""
    return Q[:, 49], np.maximum((Q[:, 83] - Q[:, 15]) / (norm.ppf(0.84) - norm.ppf(0.16)), 1e-6)


def original_forecast(Xa, ya, Qa, Xb, Qb):
    """Original forecast."""
    return Qb


def global_recalibration(Xa, ya, Qa, Xb, Qb):
    """Kuleshov et al. 2018."""
    u = draw_pit(*pit_interval(Qa, ya))
    return apply_correction(Qb, GR, (u[:, None] <= GR).mean(0))


def conformal_quantiles(Xa, ya, Qa, Xb, Qb):
    """Shift of each quantile by the errors in the record (Romano et al. 2019)."""
    r = ya[:, None] - Qa
    return np.sort(Qb + np.array([np.quantile(r[:, i], t) for i, t in enumerate(TAU)]), 1)


def scaled_conformal(Xa, ya, Qa, Xb, Qb):
    """Quantiles of the errors divided by the width of the forecast."""
    f, g = forecast_summaries(Qa), forecast_summaries(Qb)
    z = np.quantile((ya - f[:, 0]) / f[:, 1], TAU)
    return g[:, :1] + g[:, 1:2] * z


def variance_scaling(Xa, ya, Qa, Xb, Qb):
    """Levi et al. 2022, netcal package."""
    from netcal.regression import VarianceScaling

    ma, sa = gauss(Qa)
    mb, sb = gauss(Qb)
    s = VarianceScaling().fit((ma, sa), ya).transform((mb, sb))
    return mb[:, None] + np.asarray(s).reshape(-1, 1) * norm.ppf(TAU)


def mondrian(Xa, ya, Qa, Xb, Qb, k=5):
    """Correction for each of five groups of the width (Bostrom et al. 2021)."""
    a, b = forecast_summaries(Qa)[:, 1], forecast_summaries(Qb)[:, 1]
    e = np.quantile(a, np.arange(1, k) / k)
    ga, gb = np.searchsorted(e, a), np.searchsorted(e, b)
    u = draw_pit(*pit_interval(Qa, ya))
    return apply_correction(
        Qb,
        GR,
        np.array(
            [(u[ga == j][:, None] <= GR).mean(0) if (ga == j).any() else GR for j in range(k)]
        )[gb],
    )


def predictive_system(Xa, ya, Qa, Xb, Qb):
    """Conformal predictive system in five groups of the median (Vovk et al. 2019), crepes package."""
    from crepes import ConformalPredictiveSystem
    from crepes.extras import binning

    ma, sa = gauss(Qa)
    mb, sb = gauss(Qb)
    ba, edges = binning(ma, bins=5)
    bb = binning(mb, bins=edges)
    c = ConformalPredictiveSystem().fit(residuals=ya - ma, sigmas=sa, bins=ba)
    o = c.predict_percentiles(mb, sigmas=sb, bins=bb, higher_percentiles=list(range(1, 100)))
    o = np.asarray(o, float).reshape(len(mb), -1)
    return np.sort(np.clip(o, ya.min(), ya.max()), 1)


def isotonic_regression(Xa, ya, Qa, Xb, Qb):
    """Isotonic distributional regression on the median forecast."""
    from isotonic import idr_quantiles

    return idr_quantiles(forecast_summaries(Qa)[:, 0], ya, forecast_summaries(Qb)[:, 0], TAU)


def local_recalibration(Xa, ya, Qa, Xb, Qb):
    """Distribution of the PIT values of the 100 most similar past cases."""
    A, B = inputs(Xa, Qa, Xb, Qb)
    s = StandardScaler().fit(A)
    u = draw_pit(*pit_interval(Qa, ya))
    i = (
        NearestNeighbors(n_neighbors=100)
        .fit(s.transform(A))
        .kneighbors(s.transform(B), return_distance=False)
    )
    return apply_correction(Qb, GR, (u[i][:, :, None] <= GR).mean(1))


def neural_calpit(Xa, ya, Qa, Xb, Qb):
    """Cal-PIT (Dey et al. 2025), calpit package."""
    from calpit import CalPIT

    A, B = inputs(Xa, Qa, Xb, Qb)
    s = StandardScaler().fit(A)

    def f(Z):
        return np.clip(s.transform(Z), -6, 6)

    m = CalPIT(
        oversample=max(1, min(10, 15000 // len(ya))),
        lr=5e-3,
        max_epochs=200,
        patience=10,
        trainer_kwargs=dict(
            accelerator="cpu",
            devices=1,
            enable_progress_bar=False,
            logger=False,
            enable_checkpointing=False,
            enable_model_summary=False,
        ),
        random_state=0,
    ).fit(f(A), pit=np.clip(draw_pit(*pit_interval(Qa, ya)), 0, 1))
    return apply_correction(Qb, GR, m.predict(f(B), GR))


def gp_beta(Xa, ya, Qa, Xb, Qb):
    """GP-beta (Song et al. 2019), netcal package."""
    from netcal.regression import GPBeta
    import torch

    torch.manual_seed(0)
    np.random.seed(0)
    ma, sa = gauss(Qa)
    mb, sb = gauss(Qb)
    g = GPBeta(n_inducing_points=12, n_random_samples=128, n_epochs=50, use_cuda=False)
    i = np.random.default_rng(0).permutation(len(ya))[:3000]
    g.fit((ma[i], sa[i]), ya[i])
    t, p, c = g.transform((mb, sb), t=256)
    t, c = np.asarray(t), np.asarray(c)
    t = t.reshape(t.shape[0], -1)
    c = c.reshape(c.shape[0], -1)
    n = len(mb)
    if t.shape[1] != n and t.shape[0] == n:
        t, c = t.T, c.T
    t = np.broadcast_to(t, c.shape)
    return np.stack(
        [
            np.interp(TAU, np.maximum.accumulate(c[:, i]) + 1e-12 * np.arange(len(c)), t[:, i])
            for i in range(n)
        ]
    )


def boosted_calpit(Xa, ya, Qa, Xb, Qb, M=12, height=False, **over):
    """Cal-PIT with gradient-boosted trees. With height=True, the pin height is an additional input."""
    M = int(np.clip(18000 // len(ya), 3, M))
    A, B = inputs(Xa, Qa, Xb, Qb)
    lo, hi = pit_interval(Qa, ya)
    G = 0
    W = np.column_stack([np.repeat(B, len(GR), 0), np.tile(GR, len(B))])

    def at(Q, j, a):
        return read_at(norm.ppf(np.clip(a, 1e-9, 1 - 1e-9))[:, None], extend(Q)[j])[:, 0]

    if height:
        W = np.column_stack(
            [W[:, :-1], at(Qb, np.repeat(np.arange(len(B)), len(GR)), W[:, -1]), W[:, -1]]
        )
    for t in range(MODELS):
        rng = np.random.default_rng(t)
        tr, va = folds(len(ya), t)

        def mk(ii):
            j = np.repeat(ii, M)
            a = rng.random(len(j))
            return (
                np.column_stack([A[j], at(Qa, j, a), a] if height else [A[j], a]),
                (lo[j] + (hi[j] - lo[j]) * rng.random(len(j)) <= a) * 1.0,
            )

        (T, y), (V, v) = mk(tr), mk(va)
        p = dict(BST, **{"learning_rate": 0.1, **over})
        p.update(
            min_child_samples=p["min_child_samples"] * M // 2,
            monotone_constraints=[0] * (W.shape[1] - 1) + [1],
            random_state=t,
        )
        G = (
            G
            + lgb.LGBMClassifier(n_estimators=500, **p)
            .fit(T, y, eval_set=[(V, v)], callbacks=stop())
            .predict_proba(W)[:, 1]
            .reshape(len(B), -1)
            / MODELS
        )
    return apply_correction(Qb, GR, G)


def histogram_classifier(Xa, ya, Qa, Xb, Qb, K=10, **over):
    """Probabilities of ten equal intervals of the PIT value."""
    A, B = inputs(Xa, Qa, Xb, Qb)
    lh = pit_interval(Qa, ya)
    P = 0
    for t in range(MODELS):
        c = np.minimum((draw_pit(*lh, seed=t) * K).astype(int), K - 1)
        tr, va = folds(len(c), t)
        if len(np.unique(c[tr])) < K:
            return global_recalibration(Xa, ya, Qa, Xb, Qb)
        P = (
            P
            + lgb.LGBMClassifier(
                n_estimators=300, random_state=t, **dict(BST, **{"learning_rate": 0.04, **over})
            )
            .fit(A[tr], c[tr], eval_set=[(A[va], c[va])], callbacks=stop())
            .predict_proba(B)
            / MODELS
        )
    return apply_correction(Qb, np.arange(1, K) / K, np.cumsum(P, 1)[:, :-1])


def quantile_boosting(Xa, ya, Qa, Xb, Qb, **over):
    """Conditional quantiles of the PIT value."""
    A, B = inputs(Xa, Qa, Xb, Qb)
    lh = pit_interval(Qa, ya)
    q = np.array([0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95])
    P = np.zeros((len(B), len(q)))
    for t in range(MODELS):
        u = draw_pit(*lh, seed=t)
        tr, va = folds(len(u), t)
        for i, a in enumerate(q):
            P[:, i] += (
                lgb.LGBMRegressor(
                    objective="quantile",
                    alpha=a,
                    n_estimators=300,
                    random_state=t,
                    **dict(BST, **over)
                )
                .fit(A[tr], u[tr], eval_set=[(A[va], u[va])], callbacks=stop())
                .predict(B)
                / MODELS
            )
    P = np.sort(np.clip(P, 1e-9, 1 - 1e-9), 1)
    zq, zp = norm.ppf(q), norm.ppf(P)
    Z = np.stack([np.interp(norm.ppf(TAU), zq, zp[i]) for i in range(len(B))])
    g = norm.ppf(TAU)
    Z += np.minimum(g - zq[0], 0) + np.maximum(g - zq[-1], 0)
    return read_at(Z, extend(Qb))


def gaussian_boosting(Xa, ya, Qa, Xb, Qb):
    """Mean and variance of the PIT value on the normal scale, NGBoost."""
    from ngboost import NGBRegressor

    A, B = inputs(Xa, Qa, Xb, Qb)
    lh = pit_interval(Qa, ya)
    G = 0
    for t in range(MODELS):
        z = norm.ppf(np.clip(draw_pit(*lh, seed=t), 0.003, 0.997))
        tr, va = folds(len(z), t)
        g = (
            NGBRegressor(
                n_estimators=300,
                learning_rate=0.03,
                verbose=False,
                random_state=t,
                minibatch_frac=0.7,
            )
            .fit(A[tr], z[tr], X_val=A[va], Y_val=z[va], early_stopping_rounds=20)
            .pred_dist(B)
        )
        G = (
            G
            + norm.cdf((norm.ppf(GR)[None] - g.params["loc"][:, None]) / g.params["scale"][:, None])
            / MODELS
        )
    return apply_correction(Qb, GR, G)


def stacked_quantiles(Xa, ya, Qa, Xb, Qb, **over):
    """Quantiles of the difference between the outcome and the median forecast, divided by the width."""
    A, B = inputs(Xa, Qa, Xb, Qb)
    q = np.array([0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95])
    f, g = forecast_summaries(Qa), forecast_summaries(Qb)
    z = np.clip((ya - f[:, 0]) / f[:, 1], -20, 20)
    P = np.zeros((len(B), len(q)))
    for t in range(MODELS):
        tr, va = folds(len(z), t)
        for i, a in enumerate(q):
            P[:, i] += (
                lgb.LGBMRegressor(
                    objective="quantile",
                    alpha=a,
                    n_estimators=300,
                    random_state=t,
                    **dict(BST, **over)
                )
                .fit(A[tr], z[tr], eval_set=[(A[va], z[va])], callbacks=stop())
                .predict(B)
                / MODELS
            )
    from forecasters import spread

    return g[:, :1] + g[:, 1:2] * spread(P, q)


METHODS = {
    "Galton board": board,
    "Original forecast": original_forecast,
    "Global recalibration": global_recalibration,
    "Conformalized quantiles": conformal_quantiles,
    "Scaled conformal": scaled_conformal,
    "Variance scaling": variance_scaling,
    "Mondrian recalibration": mondrian,
    "Predictive system": predictive_system,
    "Isotonic distributional": isotonic_regression,
    "Local recalibration": local_recalibration,
    "Neural Cal-PIT": neural_calpit,
    "GP-beta": gp_beta,
    "Boosted Cal-PIT": boosted_calpit,
    "Histogram classifier": histogram_classifier,
    "Quantile boosting": quantile_boosting,
    "Gaussian boosting": gaussian_boosting,
    "Stacked quantiles": stacked_quantiles,
}


USE_SUMMARIES = {
    "Boosted Cal-PIT": False,
    "Neural Cal-PIT": False,
    "Stacked quantiles": False,
    "Quantile boosting": True,
    "Gaussian boosting": True,
    "Histogram classifier": True,
    "Local recalibration": True,
}
for _r, _s in USE_SUMMARIES.items():
    METHODS[_r] = with_summaries(METHODS[_r], _s)
