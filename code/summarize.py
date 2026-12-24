"""Combines the results of all cases into the CSV files, summary.txt and combined_results.npy."""

import os
import paths
import glob
import pickle
import numpy as np
import pandas as pd
import warnings

warnings.filterwarnings("ignore", category=RuntimeWarning)
from scipy.stats import wilcoxon, spearmanr

P = os.path.join(paths.RESULTS, "parts")
OUR = "Galton board"


def parts(s):
    """Saved results of one stage."""
    return [pickle.load(open(f, "rb")) for f in sorted(glob.glob(os.path.join(P, s, "*.pkl")))]


def holm(p):
    """Holm adjustment of P values."""
    p = np.asarray(p, float)
    o = np.argsort(p)
    q = np.empty(len(p))
    m = 0.0
    for i, j in enumerate(o):
        m = max(m, min(1.0, (len(p) - i) * p[j]))
        q[j] = m
    return q


def paired(T):
    """Two-sided Wilcoxon signed-rank tests of each method against the board. T holds the logarithms of the scores."""
    o = []
    for a in T.columns:
        if a == OUR:
            continue
        d = (T[a] - T[OUR]).dropna()
        o.append(
            dict(
                method=a,
                better=int((d > 0).sum()),
                n=len(d),
                excess=100 * (np.exp(d.mean()) - 1),
                median=100 * (np.exp(d.median()) - 1),
                p=wilcoxon(d).pvalue if (d != 0).any() else 1.0,
            )
        )
    r = pd.DataFrame(o)
    if r.empty:
        return r
    r["p_holm"] = holm(r.p)
    return r.sort_values("excess").reset_index(drop=True)


def main():
    out = []

    def say(*a):
        return out.append(" ".join(str(x) for x in a))

    def fmt(d):
        return d.to_string(index=False, float_format=lambda v: f"{v:.4g}")

    X = {}

    B = [x for x in parts("benchmark") if x[0]]
    if B:
        d = pd.DataFrame(sum([b[0] for b in B], []))
        n = d.groupby("method").size()
        d = d[d.method.map(n) == n.max()].copy()
        d.to_csv(os.path.join(paths.RESULTS, "benchmark.csv"), index=False)
        an = [b[1] for b in B if b[1]]
        d["l"] = np.log(d.crps)
        T = d.groupby(["data_set", "method"]).l.mean().unstack()
        say(
            "## Benchmark",
            d.data_set.nunique(),
            "data sets,",
            d.forecaster.nunique(),
            "forecasters,",
            len(d.groupby(["data_set", "forecaster"])),
            "combinations",
        )
        d["rank"] = d.groupby(["data_set", "forecaster"]).crps.rank()
        base = d[d.method == "Original forecast"].set_index(["data_set", "forecaster"]).crps
        d["gain"] = 100 * (1 - d.crps / d.set_index(["data_set", "forecaster"]).index.map(base))
        m = (
            d.groupby("method")
            .agg(
                rank=("rank", "mean"),
                gain=("gain", "mean"),
                median_gain=("gain", "median"),
                tail=("tail", "mean"),
                c50=("c50", "mean"),
                c80=("c80", "mean"),
                c90=("c90", "mean"),
                c98=("c98", "mean"),
                local=("local", "mean"),
                interval=("interval", "mean"),
                time=("time", "median"),
            )
            .reset_index()
        )
        L = (100 * (1 - np.exp(T.sub(T["Original forecast"], axis=0).mean()))).rename("geo_gain")
        say(fmt(m.merge(L, left_on="method", right_index=True).sort_values("rank")))
        say(
            "\nComparison with the board, CRPS. excess: relative difference of the score from the board, %"
        )
        r = paired(T)
        say(fmt(r))
        r.to_csv(os.path.join(paths.RESULTS, "benchmark_tests.csv"), index=False)
        for c, n in (("tail", "tail score"), ("interval", "interval score, 90%")):
            d["q"] = np.log(d[c])
            say("\nComparison with the board,", n)
            say(fmt(paired(d.groupby(["data_set", "method"]).q.mean().unstack())))
        from data_sets import AMLB

        am = ["evaluation_" + v for v in AMLB.values()]
        d["q"] = np.log(d.crps)
        say("\nAutoML benchmark, CRPS")
        say(fmt(paired(d[d.data_set.isin(am)].groupby(["data_set", "method"]).q.mean().unstack())))
        say("TabBench, CRPS")
        say(fmt(paired(d[~d.data_set.isin(am)].groupby(["data_set", "method"]).q.mean().unstack())))
        g = (
            d[d.method == OUR]
            .groupby("forecaster")
            .agg(
                gain=("gain", "mean"),
                median=("gain", "median"),
                improved=("gain", lambda s: int((s > 0).sum())),
                n=("gain", "size"),
                worst=("gain", "min"),
            )
        )
        c = d[d.method.isin([OUR, "Original forecast"])].pivot_table(
            index="forecaster", columns="method", values=["c90", "c98", "local"]
        )
        say("\nResults for each forecaster")
        say(
            g.join(c.set_axis([f"{a} {b}" for a, b in c.columns], axis=1))
            .reset_index()
            .to_string(index=False, float_format=lambda v: f"{v:.3g}")
        )
        q = d[d.method == OUR].gain
        say("improved combinations", int((q > 0).sum()), "of", len(q))
        f = d[d.method == OUR].groupby("data_set").gain.mean()
        say("data sets with a positive mean gain", int((f > 0).sum()), "of", len(f))
        A = pd.DataFrame(
            [
                dict(
                    data_set=a["data_set"],
                    forecaster=a["forecaster"],
                    bits=float(a["bits"].mean()),
                    shift=float(np.sqrt((a["coefficients"][:, 0] ** 2).mean())),
                    spread=float(a["coefficients"][:, 1].mean()),
                    skew=float(a["coefficients"][:, 2].mean()),
                    tails=float(a["coefficients"][:, 3].mean()),
                    shift_mean=float(a["coefficients"][:, 0].mean()),
                    e0=float((a["coefficients"][:, 0] ** 2).mean()),
                    e1=float((a["coefficients"][:, 1] ** 2).mean()),
                    e2=float((a["coefficients"][:, 2] ** 2).mean()),
                    e3=float((a["coefficients"][:, 3] ** 2).mean()),
                )
                for a in an
            ]
        ).merge(
            d[d.method == OUR][["data_set", "forecaster", "gain"]], on=["data_set", "forecaster"]
        )
        A.to_csv(os.path.join(paths.RESULTS, "missed_information.csv"), index=False)
        say(
            "\nMissed information (bits) and gain: Spearman",
            round(spearmanr(A.bits, A.gain)[0], 3),
            "n",
            len(A),
        )
        say(
            fmt(
                A.groupby("forecaster")[["bits", "shift", "spread", "skew", "tails"]]
                .mean()
                .reset_index()
            )
        )
        X["lean"] = {
            b: np.mean([a["lean"] for a in an if a["forecaster"] == b], 0)
            for b in d.forecaster.unique()
        }
        X["bits_pin"] = {
            b: np.mean([a["bits_pin"] for a in an if a["forecaster"] == b], 0)
            for b in d.forecaster.unique()
        }
        X["coefficients"] = {
            (x[1]["data_set"], x[1]["forecaster"]): x[1]["coefficients"]
            for x in parts("california")
        }

    A = [x[0] for x in parts("components") if x[0]]
    if A and B:
        a = pd.DataFrame(sum(A, []))
        k = d[d.method.isin([OUR, "Boosted Cal-PIT", "Original forecast"])]
        k = k.merge(a[["data_set", "forecaster"]].drop_duplicates(), on=["data_set", "forecaster"])
        a = pd.concat([a, k])
        a["l"] = np.log(a.crps)
        a.to_csv(os.path.join(paths.RESULTS, "components.csv"), index=False)
        say("\n## Components of the board,", a.forecaster.nunique(), "forecasters")
        say(fmt(paired(a.groupby(["data_set", "method"]).l.mean().unstack())))
        say(fmt(a.groupby("method")[["c90", "c98", "time"]].mean().reset_index()))

    Z = [x[0] for x in parts("published") if x[0]]
    if Z and B:
        a = pd.DataFrame(sum(Z, []))
        say(
            "\n## Published versions of Cal-PIT and GP-beta,",
            a.forecaster.nunique(),
            "forecasters,",
            a.data_set.nunique(),
            "data sets",
        )
        k = d.merge(a[["data_set", "forecaster"]].drop_duplicates(), on=["data_set", "forecaster"])
        a = pd.concat([a, k])
        a.to_csv(os.path.join(paths.RESULTS, "published_versions.csv"), index=False)
        for c in ("crps", "tail"):
            a["q"] = np.log(a[c])
            say(c)
            say(
                fmt(
                    paired(
                        a[
                            a.method.isin(
                                [
                                    OUR,
                                    "Original forecast",
                                    "Boosted Cal-PIT",
                                    "Neural Cal-PIT",
                                    "GP-beta",
                                ]
                            )
                        ]
                        .groupby(["data_set", "method"])
                        .q.mean()
                        .unstack()
                    )
                )
            )
        say(
            fmt(
                a.groupby("method")[["c50", "c80", "c90", "c98", "local", "time"]]
                .mean()
                .reset_index()
            )
        )

    R = sum([x for x in parts("record") if x], [])
    if R and B:
        a = pd.DataFrame(R)
        k = d[
            (d.data_set.isin(a.data_set.unique()))
            & d.forecaster.isin(a.forecaster.unique())
            & d.method.isin(a.method.unique())
        ].assign(n=1500)
        a = pd.concat([a, k[a.columns]])
        b = a[a.method == "Original forecast"].set_index(["data_set", "forecaster", "n"]).crps
        a["gain"] = 100 * (1 - a.crps / a.set_index(["data_set", "forecaster", "n"]).index.map(b))
        a.to_csv(os.path.join(paths.RESULTS, "record.csv"), index=False)
        say("\n## Record length,", a.data_set.nunique(), "data sets. Mean gain, %")
        say(a.pivot_table(index="method", columns="n", values="gain").round(2).to_string())
        say("median")
        say(
            a.pivot_table(index="method", columns="n", values="gain", aggfunc="median")
            .round(2)
            .to_string()
        )

    S = sum(parts("simulation"), [])
    if S:
        s = pd.DataFrame(S)
        s["over"] = 100 * (s.score / s.truth - 1)
        s["forecast_excess"] = 100 * (s.forecast / s.truth - 1)
        s["left"] = (s.score - s.truth) / (s.forecast - s.truth)
        s.to_csv(os.path.join(paths.RESULTS, "simulation.csv"), index=False)
        say(
            "\n## Simulations: CRPS above the CRPS of the true distribution, %, simulations",
            s.seed.nunique(),
        )
        t = s.pivot_table(index=["kind", "n"], columns="method", values="over")
        t.insert(0, "Original forecast", s.groupby(["kind", "n"]).forecast_excess.mean())
        say(t.round(2).to_string())
    V = parts("recovery")
    if V:

        def L(p):
            return np.log(np.clip(p, 1e-4, 1 - 1e-4) / (1 - np.clip(p, 1e-4, 1 - 1e-4)))

        o = []
        for v in V:
            w = v["visits"]
            a, b = L(v["true"]), L(v["learned"])
            m = np.average(a, weights=w)
            o.append(
                dict(
                    kind=v["kind"],
                    n=v["n"],
                    slot_bits=v["slot_bits"].mean(),
                    pin_bits=v["pin_bits"].mean(),
                    max_gap=np.abs(v["slot_bits"] - v["pin_bits"]).max(),
                    recovered=v["kept"].mean(),
                    r=np.corrcoef((a * w).sum(1) / w.sum(1), (b * w).sum(1) / w.sum(1))[0, 1],
                    R2=1
                    - np.average((a - b) ** 2, weights=w) / np.average((a - m) ** 2, weights=w),
                    corr=(
                        np.average((a - m) * (b - np.average(b, weights=w)), weights=w)
                        / np.sqrt(
                            np.average((a - m) ** 2, weights=w)
                            * np.average((b - np.average(b, weights=w)) ** 2, weights=w)
                        )
                    ),
                )
            )
        o = pd.DataFrame(o)
        say("\n## True and learned pins")
        say(fmt(o.groupby(["kind", "n"]).mean().reset_index()))
        X["recovery"] = [
            dict(
                kind=v["kind"],
                n=v["n"],
                true=v["true"][v["a"] > 0.6].mean(0),
                learned=v["learned"][v["a"] > 0.6].mean(0),
                slot_bits=v["slot_bits"][:150],
                pin_bits=v["pin_bits"][:150],
                kept=float(v["kept"].mean()),
                missed=float(v["slot_bits"].mean()),
            )
            for v in V
        ]

    F = [x for x in parts("influenza") if x]
    if F:
        f = pd.DataFrame(sum([x["rows"] for x in F], []))
        f.to_csv(os.path.join(paths.RESULTS, "flusight.csv"), index=False)
        for ss, nm in (
            ((2025, 2026), "seasons 2025-26 and 2026-27"),
            ((2025,), "season 2025-26"),
            ((2026,), "season 2026-27, first 10 weeks"),
            ((2024,), "season 2024-25"),
        ):
            g = f[f.season.isin(ss)]
            if not len(g):
                continue
            for c in ("lwis", "wis"):
                T = np.log(g.pivot_table(index=["team", "season"], columns="method", values=c))
                T = T.dropna(axis=1, how="all")
                U = T.groupby("team").mean()
                b = T["Original forecast"]
                G = 100 * (1 - np.exp(T.sub(b, axis=0)))
                say(
                    f"\n## FluSight {nm}, {'log' if c=='lwis' else 'natural'} scale WIS, {len(T)} pairs of a system and a season, {len(U)} systems"
                )
                q = (
                    pd.DataFrame(
                        dict(
                            gain_geo=100 * (1 - np.exp(T.sub(b, axis=0).mean())),
                            gain_median=G.median(),
                            improved=(G > 0).sum(),
                            rank=T.rank(axis=1).mean(),
                            c50=g.groupby("method").c50.mean(),
                            c80=g.groupby("method").c80.mean(),
                            c95=g.groupby("method").c95.mean(),
                            time=g.groupby("method").time.median(),
                        )
                    )
                    .sort_values("rank")
                    .reset_index()
                )
                say(fmt(q))
                say(fmt(paired(U)))
        Z = pd.DataFrame(
            [
                dict(
                    team=x["rows"][0]["team"],
                    season=x["rows"][0]["season"],
                    bits=x["bits"],
                    **{
                        k: float(v)
                        for k, v in zip(("shift", "spread", "skew", "tails"), x["coefficients"])
                    },
                )
                for x in F
            ]
        )
        say("\nMissed information and patterns, influenza")
        say(fmt(Z))
        X["flu"] = [
            dict(
                rows=x["rows"],
                loc=np.unique(x["loc"]),
                **{
                    k: np.array(
                        [x["q"][r]["lwis"][x["loc"] == l].mean() for l in np.unique(x["loc"])]
                    )
                    for k, r in (("a", "Original forecast"), ("b", OUR))
                },
            )
            for x in F
        ]
        for x in F:
            if x["rows"][0]["team"] == "FluSight-ensemble" and x["rows"][0]["season"] == 2025:
                m = x["loc"] == "US"
                X["flu_us"] = dict(
                    ref=x["ref"][m],
                    h=x["h"][m],
                    q={r: x["q"][r]["q"][m] for r in x["q"]},
                    wis={
                        r: (float(x["q"][r]["lwis"][m].mean()), float(x["q"][r]["wis"][m].mean()))
                        for r in x["q"]
                    },
                )
                say(
                    "\nCombined forecast, whole country, 2025-26, WIS on the log and natural scale",
                    X["flu_us"]["wis"],
                )
        X["flu_lean"] = {(x["rows"][0]["team"], x["rows"][0]["season"]): x["lean"] for x in F}
    open(os.path.join(paths.RESULTS, "summary.txt"), "w").write("\n".join(out) + "\n")
    np.save(os.path.join(paths.RESULTS, "combined_results.npy"), X, allow_pickle=True)
    print("\n".join(out))


if __name__ == "__main__":
    main()
