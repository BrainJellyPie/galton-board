"""Comparison of the inputs and parameters on the 44 tuning data sets: python tuning.py

The forecasts of the tuning data sets are required in cache/ (make_forecasts.py). Writes
results/tuning.csv.
"""

import paths
import glob
import os
import pickle
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
import board as B
import recalibration as R
from evaluation import scores

FORECASTERS = ["LightGBM quantile", "CatBoost uncertainty", "Deep ensemble"]
BASE = dict(cols=0.8)
VARIANTS = {
    "Galton board, with summaries": dict(BASE, summaries=True),
    "Galton board": BASE,
    "Height as a value only": dict(BASE, height="value"),
    "Relative height only": dict(BASE, height="relative"),
    "Smaller leaves": dict(BASE, min_rows=4),
    "All inputs in each tree": dict(cols=1.0),
    "Learning rate 0.05": dict(BASE, lr=0.05),
}
METHODS = {
    "Quantile boosting": R.quantile_boosting,
    "Gaussian boosting": R.gaussian_boosting,
    "Histogram classifier": R.histogram_classifier,
    "Boosted Cal-PIT": R.boosted_calpit,
    "Boosted Cal-PIT with pin heights": lambda *a: R.boosted_calpit(*a, height=True),
    "Stacked quantiles": R.stacked_quantiles,
    "Local recalibration": R.local_recalibration,
}


def case(name, base):
    """Scores of all variants for one forecaster and one data set."""
    D = pickle.load(open(os.path.join(paths.CACHE, f"{name}_0.pkl"), "rb"))
    Qa, Qb = [np.sort(q.astype(float), 1) for q in D["Q"][base]]
    args = (D["Xa"], D["ya"], Qa, D["Xb"], Qb)
    forecasts = {k: B.board(*args, **v) for k, v in VARIANTS.items()}
    for k, f in METHODS.items():
        for s in (True, False):
            Q = np.sort(R.with_summaries(f, s)(*args), 1)
            forecasts[k + (", with summaries" if s else "")] = B.nearest_observed(Q, D["ya"])
    groups = np.zeros(len(D["yb"]), int)
    return [
        dict(data_set=name, forecaster=base, method=k, **scores(np.sort(Q, 1), D["yb"], groups))
        for k, Q in forecasts.items()
    ]


def main():
    """All tuning data sets and the summary table."""
    names = sorted(
        os.path.basename(f)[:-6] for f in glob.glob(os.path.join(paths.CACHE, "tuning_*_0.pkl"))
    )
    out = Parallel(int(os.environ.get("GALTON_JOBS", "2")))(
        delayed(case)(n, b) for n in names for b in FORECASTERS
    )
    d = pd.DataFrame(sum(out, []))
    d.to_csv(os.path.join(paths.RESULTS, "tuning_scores.csv"), index=False)
    L = {
        c: np.log(
            d.assign(v=d[c]).pivot_table(
                index=["data_set", "forecaster"], columns="method", values="v"
            )
        )
        .groupby("data_set")
        .mean()
        for c in ("crps", "tail")
    }

    def percent(x):
        return 100 * (np.exp(x.mean()) - 1)

    rows = []
    for k in ["Galton board", *METHODS]:
        change = L["crps"][k] - L["crps"][k + ", with summaries"]
        use = change.mean() > 0
        best = k + (", with summaries" if use else "")
        rows.append(
            dict(
                method=k,
                change=percent(change),
                lower=int((change < 0).sum()),
                summaries=use,
                crps=percent(L["crps"][best] - L["crps"]["Galton board"]),
                tail=percent(L["tail"][best] - L["tail"]["Galton board"]),
            )
        )
    pd.DataFrame(rows).round(2).to_csv(os.path.join(paths.RESULTS, "tuning.csv"), index=False)
    for k in VARIANTS:
        print(k, round(percent(L["crps"][k] - L["crps"]["Galton board"]), 2))


if __name__ == "__main__":
    main()
