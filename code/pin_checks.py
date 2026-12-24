"""Agreement of the fitted pins with the unique board of the same slot shares, and the
gained information of the test cases in ten groups by the estimated missed information."""

import os
import paths
import numpy as np
import pandas as pd
from board import Lattice
from scipy.stats import spearmanr

LAT = Lattice(20)


def R(f):
    return os.path.join(paths.RESULTS, f)


s = pd.read_csv(R("slot_information.csv"))
a = pd.read_csv(R("missed_information.csv"))
z = LAT.z
w = np.sqrt(LAT.visit)
M = np.column_stack([np.ones_like(z), z, z**2, z**3])
q, _ = np.linalg.qr(M * w[:, None])
E, C = [f"e{i}" for i in range(4)], [f"c{i}" for i in range(4)]
o, G = [], []
for x in s.itertuples():
    f = np.load(
        os.path.join(paths.CACHE, "slots", f"{x.data_set}__{x.forecaster}.npz".replace(" ", "-"))
    )
    S = np.maximum(f["S"].astype(float), 1e-300)
    S /= S.sum(1, keepdims=True)
    J = f["J"]
    est = (S * np.log2(S / LAT.slot)).sum(1)
    gain = np.log2(S[np.arange(len(J)), J] / LAT.slot[J])
    P = LAT.unique_board(S)
    L = np.log(np.clip(P, 1e-6, 1) / np.clip(1 - P, 1e-6, 1))
    c = ((L * w @ q) ** 2).mean(0)
    o.append(
        dict(
            data_set=x.data_set,
            forecaster=x.forecaster,
            pin_bits=x.pin_bits,
            slot_bits=x.slot_bits,
            gained_information=x.gained_information,
            **dict(zip(C, c)),
            squared_leans=((L * w) ** 2).sum(1).mean(),
        )
    )
    d = pd.qcut(pd.Series(est).rank(method="first"), 10, labels=False)
    G.append(
        pd.DataFrame(
            dict(
                data_set=x.data_set, forecaster=x.forecaster, group=d + 1, estimated=est, gain=gain
            )
        )
        .groupby(["data_set", "forecaster", "group"], as_index=False)
        .mean()
    )
o = pd.DataFrame(o).merge(a[["data_set", "forecaster"] + E], on=["data_set", "forecaster"])
G = pd.concat(G)
o.to_csv(R("pin_checks.csv"), index=False)
g = G.groupby("group")[["estimated", "gain"]].mean()
g.to_csv(R("pin_groups.csv"))
print(
    "1 pins/slots, all combinations",
    round(o.pin_bits.sum() / o.slot_bits.sum(), 4),
    "rank correlation",
    round(spearmanr(o.pin_bits, o.slot_bits)[0], 4),
    "n",
    len(o),
)


def p(c):
    return (100 * o[c].div(o[c].sum(axis=1), axis=0)).groupby(o.forecaster).mean()


A, B = p(E).values, p(C).values
print(
    "2 largest change of a proportion",
    round(np.abs(A - B).max(), 2),
    "points, same largest pattern",
    int((A.argmax(1) == B.argmax(1)).sum()),
    "of",
    len(A),
)
print("3", g.round(3).to_string())
t = G.pivot_table(index=["data_set", "forecaster"], columns="group", values="gain")
print("  highest group above lowest group in", int((t[10] > t[1]).sum()), "of", len(t))
print(
    "4 share of the squared leans in the four patterns",
    round(o[C].sum().sum() / o.squared_leans.sum(), 4),
)
print(
    "  gain above the estimate for",
    int(
        (
            o.groupby("forecaster").gained_information.mean()
            > o.groupby("forecaster").slot_bits.mean()
        ).sum()
    ),
    "of 10 forecasters",
)
