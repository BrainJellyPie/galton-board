"""All experiments: python run_analyses.py [stage ...]

Stages: data, forecasts, benchmark, components, record, simulation, recovery, influenza, california
and published. The results of each case are saved in results/parts, and summarize.py combines them.
"""

import os
import sys
import paths
import glob
import time
import pickle
import numpy as np
import warnings

warnings.filterwarnings("ignore")
from joblib import Parallel, delayed

PARTS = os.path.join(paths.RESULTS, "parts")
os.makedirs(PARTS, exist_ok=True)
JOBS = int(os.environ.get("GALTON_JOBS", "2"))
DATA_SETS = sorted(
    os.path.basename(f)[:-4] for f in glob.glob(os.path.join(paths.DATA, "evaluation_*.npz"))
)
VARIANTS = {
    "No pin heights": dict(height=False),
    "No common lean": dict(common=False),
    "Common lean only": dict(local=False),
    "Rescaled leans": dict(rescale=True),
    "With forecast summaries": dict(summaries=True),
    "Simulated turns": dict(simulated_turns=True),
    "One model": dict(models=1),
    "10 rows of pins": dict(K=10),
    "40 rows of pins": dict(K=40),
}


def keep(stage, key, f, *a, **k):
    """Runs one case and saves the result."""
    p = os.path.join(PARTS, stage, key.replace("/", "_").replace(" ", "-") + ".pkl")
    os.makedirs(os.path.dirname(p), exist_ok=True)
    if os.path.exists(p):
        return
    try:
        r = f(*a, **k)
    except Exception as e:
        print("ERROR", stage, key, repr(e)[:300], flush=True)
        return
    pickle.dump(r, open(p + ".tmp", "wb"))
    os.replace(p + ".tmp", p)
    print(stage, key, time.strftime("%H:%M:%S"), flush=True)


def in_parallel(J):
    """Runs many cases in parallel."""
    Parallel(JOBS)(delayed(keep)(*j) for j in J)


def forecasts():
    """Forecasts of the ten forecasters."""
    from make_forecasts import make

    Parallel(JOBS)(delayed(make)(t) for t in DATA_SETS)


PUBLISHED = ["Neural Cal-PIT", "GP-beta"]


def bench_case(t, b):
    from evaluation import evaluate
    import recalibration as R

    return evaluate(t, 0, b, which=[r for r in R.METHODS if r not in PUBLISHED])


def published_case(t, b):
    from evaluation import evaluate

    return evaluate(t, 0, b, which=PUBLISHED, keep_board=False)


def run_benchmark():
    """Recalibration methods on 24 data sets and ten forecasters."""
    from forecasters import FORECASTERS

    in_parallel(
        [("benchmark", f"{t}__{b}", bench_case, t, b) for b in FORECASTERS for t in DATA_SETS]
    )


def california():
    """Board for the California housing data."""
    from evaluation import evaluate

    keep(
        "california",
        "california",
        evaluate,
        "tuning_california_housing",
        0,
        "CatBoost uncertainty",
        which=["Galton board", "Original forecast"],
    )


def published():
    """Published versions of Cal-PIT and GP-beta."""

    in_parallel(
        [
            ("published", f"{t}__{b}", published_case, t, b)
            for t in DATA_SETS
            for b in ("LightGBM quantile", "CatBoost uncertainty", "Deep ensemble")
        ]
    )


def component_case(t, b):
    from evaluation import evaluate
    import recalibration as R
    from functools import partial

    n = "Boosted Cal-PIT with pin heights"
    R.METHODS[n] = R.with_summaries(partial(R.boosted_calpit, height=True), False)
    try:
        return evaluate(t, 0, b, which=[n], extra=VARIANTS, keep_board=False)
    finally:
        R.METHODS.pop(n)


def components():
    """Components of the board."""
    in_parallel(
        [
            ("components", f"{t}__{b}", component_case, t, b)
            for t in DATA_SETS
            for b in ("LightGBM quantile", "CatBoost uncertainty", "Deep ensemble")
        ]
    )


def record_case(t, b, n):
    """Recalibration with n cases of the record."""
    import evaluation as B

    D = pickle.load(open(os.path.join(paths.CACHE, f"{t}_0.pkl"), "rb"))
    if len(D["ya"]) < 1500:
        return []
    i = np.random.default_rng(n).permutation(1500)[:n]
    E = dict(
        Xa=D["Xa"][i], ya=D["ya"][i], Xb=D["Xb"], yb=D["yb"], Q={b: (D["Q"][b][0][i], D["Q"][b][1])}
    )
    s = f"_rec{n}_{b.replace(' ','')}"
    f = os.path.join(paths.CACHE, f"{t}_0{s}.pkl")
    pickle.dump(E, open(f, "wb"))
    r, _ = B.evaluate(
        t,
        0,
        b,
        which=[
            "Galton board",
            "Original forecast",
            "Global recalibration",
            "Scaled conformal",
            "Boosted Cal-PIT",
            "Histogram classifier",
            "Quantile boosting",
            "Stacked quantiles",
        ],
        keep_board=False,
        suffix=s,
    )
    os.remove(f)
    return [dict(x, n=n) for x in r]


def record():
    """Record length."""
    in_parallel(
        [
            ("record", f"{t}__{b}__{n}", record_case, t, b, n)
            for t in DATA_SETS
            for b in ("CatBoost uncertainty", "Deep ensemble")
            for n in (100, 200, 400, 800)
        ]
    )


def simulation_case(f, n, s):
    import simulation as S

    return S.case(
        f,
        n,
        s,
        [
            "Galton board",
            "Global recalibration",
            "Scaled conformal",
            "Boosted Cal-PIT",
            "Histogram classifier",
            "Quantile boosting",
            "Stacked quantiles",
        ],
    )


def simulation():
    """Recalibration of simulated forecasts."""
    from simulation import TYPES

    in_parallel(
        [
            ("simulation", f"{f}__{n}__{s}", simulation_case, f, n, s)
            for s in range(6)
            for f in TYPES
            for n in (250, 500, 1000, 2000, 4000)
        ]
    )


def recovery_case(f, n, s):
    import simulation as S

    return S.recovery(f, n, s)


def recovery():
    """Recovery of the missed information."""
    from simulation import TYPES

    in_parallel(
        [
            ("recovery", f"{f}__{n}__{s}", recovery_case, f, n, s)
            for f in TYPES
            for n in (1500, 6000)
            for s in range(3)
        ]
    )


def influenza_case(team, season):
    """Recalibration of one season of one forecasting system with the earlier seasons of the system."""
    import influenza as flu
    import recalibration as R
    from board import board
    import evaluation as B

    f = os.path.join(paths.CACHE, f"influenza_rows_{team}.pkl")
    if not os.path.exists(f):
        pickle.dump(flu.rows(team), open(f, "wb"))
    D = pickle.load(open(f, "rb"))
    a = D["season"] < season
    b = D["season"] == season
    if a.sum() < 1000 or b.sum() < 500 or len(np.unique(D["loc"][b])) < 30:
        return None
    R.set_groups(D["ref"][a])
    A = (D["X"][a], D["ly"][a], D["L99"][a], D["X"][b], D["L99"][b])
    y = D["y"][b]
    o = []
    keepq = {}
    for r in [r for r in R.METHODS if r not in PUBLISHED]:
        t = time.time()
        try:
            if r == "Original forecast":
                q = D["Q23"][b]
            elif r == "Galton board":
                L, pin, _ = board(*A, groups=D["ref"][a], full=True)
                q = flu.to23(np.sort(L, 1), D["c"][b])
                lean = (pin - 0.5).mean(0)
                S, V = B.LAT.sweep(pin)
                bits = B.pin_information(pin, V).sum(1).mean()
                md = B.pattern_coefficients(pin).mean(0)
            else:
                q = flu.to23(np.sort(R.METHODS[r](*A), 1), D["c"][b])
        except Exception as e:
            print("ERROR", team, season, r, repr(e)[:200], flush=True)
            continue
        q = np.sort(q, 1)
        w = flu.wis(q, y)
        lw = flu.log_wis(q, y)
        o.append(
            dict(
                team=team,
                season=season,
                method=r,
                wis=w.mean(),
                lwis=lw.mean(),
                c50=np.mean((y >= q[:, 6]) & (y <= q[:, 16])),
                c80=np.mean((y >= q[:, 3]) & (y <= q[:, 19])),
                c95=np.mean((y >= q[:, 1]) & (y <= q[:, 21])),
                time=time.time() - t,
                n_learn=int(a.sum()),
                n_test=int(b.sum()),
            )
        )
        if r in ("Original forecast", "Galton board"):
            keepq[r] = dict(
                q=q.astype(np.float32), wis=w.astype(np.float32), lwis=lw.astype(np.float32)
            )
    return dict(
        rows=o,
        q=keepq,
        y=y,
        ref=D["ref"][b],
        loc=D["loc"][b],
        h=D["h"][b],
        lean=lean,
        bits=bits,
        coefficients=md,
    )


def influenza():
    """Influenza forecasts."""
    import influenza as flu

    T = sorted(set(flu.hub()["team"]))
    in_parallel(
        [("influenza", f"{t}__{s}", influenza_case, t, s) for s in (2025, 2026, 2024) for t in T]
    )


def data():
    """Download of all data."""
    from data_sets import fetch_tuning, fetch_evaluation_sets

    fetch_tuning()
    fetch_evaluation_sets()
    from download_influenza import main

    os.path.exists(os.path.join(paths.DATA, "flusight.npz")) or main()


STAGES = {
    "data": data,
    "forecasts": forecasts,
    "benchmark": run_benchmark,
    "components": components,
    "record": record,
    "simulation": simulation,
    "recovery": recovery,
    "influenza": influenza,
    "california": california,
    "published": published,
}
if __name__ == "__main__":
    for s in sys.argv[1:] or STAGES:
        t = time.time()
        STAGES[s]()
        print("STAGE", s, round(time.time() - t), "s", flush=True)
