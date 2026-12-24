"""The ten forecasters. Each function is trained on (Xa, ya) and returns 99 quantiles for the inputs Xb."""

import paths
import warnings

warnings.filterwarnings("ignore")
import numpy as np
from scipy.stats import norm
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

TAU = np.arange(1, 100) / 100.0
T19 = np.arange(1, 20) / 20.0
LGB = dict(
    learning_rate=0.05,
    num_leaves=15,
    min_child_samples=20,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.8,
    verbose=-1,
    num_threads=1,
)


def split(n, seed=0):
    """Division into 80% for training and 20% for early stopping."""
    r = np.random.default_rng(seed).permutation(n)
    return r[n // 5 :], r[: n // 5]


def spread(Q, t=T19):
    """Interpolation of 19 quantiles to 99 quantiles on the normal scale."""
    Q = np.sort(Q, 1)
    g = norm.ppf(t)
    G = norm.ppf(TAU)
    o = np.empty((len(Q), 99))
    a = G < g[0]
    b = G > g[-1]
    for i in range(len(Q)):
        o[i] = np.interp(G, g, Q[i])
        o[i, a] = Q[i, 0] + (G[a] - g[0]) * (Q[i, 1] - Q[i, 0]) / (g[1] - g[0])
        o[i, b] = Q[i, -1] + (G[b] - g[-1]) * (Q[i, -1] - Q[i, -2]) / (g[-1] - g[-2])
    return o


def quantile_forest(Xa, ya, Xb):
    from quantile_forest import RandomForestQuantileRegressor as R

    return np.asarray(
        R(200, min_samples_leaf=5, max_features=0.5, random_state=0, n_jobs=1)
        .fit(Xa, ya)
        .predict(Xb, quantiles=list(TAU))
    )


def lightgbm_quantile(Xa, ya, Xb):
    import lightgbm as lgb

    tr, va = split(len(ya))
    cb = [lgb.early_stopping(30, verbose=False)]
    return spread(
        np.column_stack(
            [
                lgb.LGBMRegressor(objective="quantile", alpha=t, n_estimators=500, **LGB)
                .fit(Xa[tr], ya[tr], eval_set=[(Xa[va], ya[va])], callbacks=cb)
                .predict(Xb)
                for t in T19
            ]
        )
    )


def lightgbm_conformal(Xa, ya, Xb):
    import lightgbm as lgb

    tr, va = split(len(ya))
    m = lgb.LGBMRegressor(n_estimators=800, **LGB).fit(
        Xa[tr],
        ya[tr],
        eval_set=[(Xa[va], ya[va])],
        callbacks=[lgb.early_stopping(30, verbose=False)],
    )
    return m.predict(Xb)[:, None] + np.quantile(ya[va] - m.predict(Xa[va]), TAU)


def ngboost(Xa, ya, Xb):
    from ngboost import NGBRegressor

    tr, va = split(len(ya))
    g = (
        NGBRegressor(
            n_estimators=500, learning_rate=0.03, verbose=False, random_state=0, minibatch_frac=0.8
        )
        .fit(Xa[tr], ya[tr], X_val=Xa[va], Y_val=ya[va], early_stopping_rounds=30)
        .pred_dist(Xb)
    )
    return g.params["loc"][:, None] + g.params["scale"][:, None] * norm.ppf(TAU)


def catboost_uncertainty(Xa, ya, Xb):
    from catboost import CatBoostRegressor

    tr, va = split(len(ya))
    c = (
        CatBoostRegressor(
            loss_function="RMSEWithUncertainty",
            iterations=800,
            learning_rate=0.05,
            depth=6,
            verbose=0,
            thread_count=1,
            random_seed=0,
            allow_writing_files=False,
        )
        .fit(Xa[tr], ya[tr], eval_set=(Xa[va], ya[va]), early_stopping_rounds=30)
        .predict(Xb)
    )
    return c[:, 0:1] + np.sqrt(np.maximum(c[:, 1:2], 1e-9)) * norm.ppf(TAU)


def catboost_quantile(Xa, ya, Xb):
    from catboost import CatBoostRegressor

    tr, va = split(len(ya))
    f = "MultiQuantile:alpha=" + ",".join(f"{t:.2f}" for t in T19)
    return spread(
        CatBoostRegressor(
            loss_function=f,
            iterations=800,
            learning_rate=0.08,
            depth=6,
            verbose=0,
            thread_count=1,
            random_seed=0,
            allow_writing_files=False,
        )
        .fit(Xa[tr], ya[tr], eval_set=(Xa[va], ya[va]), early_stopping_rounds=30)
        .predict(Xb)
    )


def gaussian_process(Xa, ya, Xb):
    from sklearn.gaussian_process import GaussianProcessRegressor as GP
    from sklearn.gaussian_process.kernels import RBF, WhiteKernel, ConstantKernel

    s = StandardScaler().fit(Xa)
    i = np.random.default_rng(1).permutation(len(ya))[:600]
    a, b = (
        GP(ConstantKernel(1.0) * RBF(np.sqrt(Xa.shape[1])) + WhiteKernel(0.3), normalize_y=True)
        .fit(s.transform(Xa)[i], ya[i])
        .predict(s.transform(Xb), return_std=True)
    )
    return a[:, None] + b[:, None] * norm.ppf(TAU)


def deep_ensemble(Xa, ya, Xb, members=5, epochs=400, patience=40):
    import torch

    torch.set_num_threads(1)
    s = StandardScaler().fit(Xa)
    my, sy = ya.mean(), ya.std() + 1e-12

    def f(X):
        return torch.tensor(np.clip(s.transform(X), -6, 6), dtype=torch.float32)

    A, B = f(Xa), f(Xb)
    Y = torch.tensor((ya - my) / sy, dtype=torch.float32)
    M = []
    S = []
    for e in range(members):
        torch.manual_seed(e)
        tr, va = split(len(ya), e)
        d = A.shape[1]
        net = torch.nn.Sequential(
            torch.nn.Linear(d, 64),
            torch.nn.SiLU(),
            torch.nn.Linear(64, 64),
            torch.nn.SiLU(),
            torch.nn.Linear(64, 2),
        )
        opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-3)

        def nll(i):
            o = net(A[i])
            v = torch.nn.functional.softplus(o[:, 1]) + 1e-4
            return (0.5 * torch.log(v) + 0.5 * (Y[i] - o[:, 0]) ** 2 / v).mean()

        best, wait, keep = np.inf, 0, None
        g = torch.Generator().manual_seed(e)
        for ep in range(epochs):
            net.train()
            p = torch.tensor(tr)[torch.randperm(len(tr), generator=g)]
            for b in p.split(128):
                opt.zero_grad()
                nll(b).backward()
                opt.step()
            with torch.no_grad():
                v = float(nll(torch.tensor(va)))
            if v < best - 1e-4:
                best, wait, keep = v, 0, {k: t.clone() for k, t in net.state_dict().items()}
            else:
                wait += 1
            if wait >= patience:
                break
        net.load_state_dict(keep)
        with torch.no_grad():
            o = net(B)
            M.append(o[:, 0].numpy())
            S.append((torch.nn.functional.softplus(o[:, 1]) + 1e-4).numpy())
    M, S = np.array(M, float), np.array(S, float)
    m = M.mean(0)
    v = (S + M**2).mean(0) - m**2
    return my + sy * (m[:, None] + np.sqrt(v)[:, None] * norm.ppf(TAU))


def nearest_neighbors(Xa, ya, Xb):
    s = StandardScaler().fit(Xa)
    i = (
        NearestNeighbors(n_neighbors=30)
        .fit(s.transform(Xa))
        .kneighbors(s.transform(Xb), return_distance=False)
    )
    return np.quantile(ya[i], TAU, axis=1).T


def tabpfn(Xa, ya, Xb):
    import torch

    torch.set_num_threads(1)
    from tabpfn import TabPFNRegressor
    from tabpfn.constants import ModelVersion

    m = TabPFNRegressor.create_default_for_version(
        ModelVersion.V2,
        device="cpu",
        n_estimators=2,
        ignore_pretraining_limits=True,
        random_state=0,
    ).fit(Xa, ya)
    return np.array(m.predict(Xb, output_type="quantiles", quantiles=list(TAU))).T


FORECASTERS = {
    "Quantile forest": quantile_forest,
    "LightGBM quantile": lightgbm_quantile,
    "LightGBM conformal": lightgbm_conformal,
    "NGBoost": ngboost,
    "CatBoost uncertainty": catboost_uncertainty,
    "CatBoost quantile": catboost_quantile,
    "Gaussian process": gaussian_process,
    "Deep ensemble": deep_ensemble,
    "Nearest neighbors": nearest_neighbors,
    "TabPFN": tabpfn,
}


def cross_validated(f, Xa, ya, folds=5, seed=0):
    """Forecasts for the cases of the record from models trained without the case."""
    k = np.random.default_rng(seed).permutation(len(ya)) % folds
    Q = np.empty((len(ya), 99))
    for i in range(folds):
        Q[k == i] = f(Xa[k != i], ya[k != i], Xa[k == i])
    return np.sort(Q, 1)
