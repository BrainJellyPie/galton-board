"""Forecasts of the ten forecasters for the record (cross-validation) and for the test cases."""

import os
import sys
import paths
import time
import pickle
import numpy as np
from forecasters import FORECASTERS, cross_validated
from data_sets import load


def make(name, seed=0, n=1500, m=2000, which=None, tag=""):
    """Forecasts of all forecasters for one data set."""
    f = os.path.join(paths.CACHE, f"{name}_{seed}{tag}.pkl")
    Xa, ya, Xb, yb = load(name, seed, n, m)
    D = (
        pickle.load(open(f, "rb"))
        if os.path.exists(f)
        else dict(Xa=Xa, ya=ya, Xb=Xb, yb=yb, Q={}, t={})
    )
    for a in which or FORECASTERS:
        if a in D["Q"]:
            continue
        t = time.time()
        try:
            Q = cross_validated(FORECASTERS[a], Xa, ya, 3 if a == "TabPFN" else 5)
            D["Q"][a] = (
                Q.astype(np.float32),
                np.sort(FORECASTERS[a](Xa, ya, Xb), 1).astype(np.float32),
            )
            D["t"][a] = time.time() - t
            pickle.dump(D, open(f + ".tmp", "wb"))
            os.replace(f + ".tmp", f)
        except Exception as e:
            print("ERROR", name, a, repr(e)[:300], flush=True)
    print(name, Xa.shape, len(yb), {a: round(v, 1) for a, v in D["t"].items()}, flush=True)
    return D


if __name__ == "__main__":
    from joblib import Parallel, delayed

    Parallel(2)(delayed(make)(k) for k in sys.argv[1:])
