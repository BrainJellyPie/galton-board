"""Shares of the slots, missed information and gained information for each forecaster and data set."""

import os
import paths
import pickle
import glob
import numpy as np
import pandas as pd
import warnings

warnings.filterwarnings("ignore")
from joblib import Parallel, delayed
import recalibration as R
from board import Lattice, board, pit_interval, pin_information

LAT = Lattice(20)
OUT = os.path.join(paths.CACHE, "slots")
os.makedirs(OUT, exist_ok=True)


def one(f, b):
    """Shares of the slots and missed information for the data file f and the forecaster b."""
    t = os.path.basename(f)[:-6]
    p = os.path.join(OUT, f"{t}__{b}.npz".replace(" ", "-"))
    if not os.path.exists(p):
        D = pickle.load(open(f, "rb"))
        R.set_groups(None)
        Xa, ya, Xb, yb = D["Xa"], D["ya"], D["Xb"], D["yb"]
        Qa, Qb = [np.sort(q.astype(float), 1) for q in D["Q"][b]]
        Q, pin, _ = board(Xa, ya, Qa, Xb, Qb, full=True)
        S, V = LAT.sweep(pin)
        lo, hi = pit_interval(Qb, yb)
        u = lo + (hi - lo) * np.random.default_rng(0).random(len(lo))
        J = np.minimum(np.searchsorted(LAT.edge, u), 20)
        e = yb[:, None] - np.sort(Q, 1)
        T = np.arange(1, 100) / 100
        crps = 2 * np.maximum(T * e, (T - 1) * e).mean()
        np.savez_compressed(
            p,
            S=S.astype(np.float32),
            J=J,
            crps=crps,
            pin_bits=pin_information(pin, V).sum(1).astype(np.float32),
        )
    z = np.load(p)
    S = np.maximum(z["S"].astype(float), 1e-300)
    S /= S.sum(1, keepdims=True)
    k = (S * np.log2(S / LAT.slot)).sum(1)
    J = z["J"]
    g = np.log2(S[np.arange(len(J)), J] / LAT.slot[J])
    m = S.mean(0)
    return dict(
        data_set=t,
        forecaster=b,
        slot_bits=k.mean(),
        slot_bits_median=np.median(k),
        pin_bits=float(z["pin_bits"].mean()),
        gained_information=g.mean(),
        common=(m * np.log2(m / LAT.slot)).sum(),
        crps=float(z["crps"]),
        n=len(J),
    )


if __name__ == "__main__":
    from forecasters import FORECASTERS

    F = sorted(glob.glob(os.path.join(paths.CACHE, "evaluation_*_0.pkl")))
    print(len(F), flush=True)
    o = Parallel(2, verbose=1)(delayed(one)(f, b) for f in F for b in FORECASTERS)
    d = pd.DataFrame(o)
    d.to_csv(os.path.join(paths.RESULTS, "slot_information.csv"), index=False)
    print(d.groupby("forecaster")[["slot_bits", "pin_bits", "gained_information"]].mean())
