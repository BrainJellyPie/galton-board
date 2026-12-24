"""Download and preparation of the public data sets."""

import os
import paths
import io
import json
import time
import urllib.request
import numpy as np

OPENML = [
    "Ailerons",
    "delays_zurich_transport",
    "nyc-taxi-green-dec-2016",
    "diamonds",
    "medical_charges",
    "BNG_breastTumor",
    "BNG_lowbwt",
    "BNG_echoMonths",
    "bodyfat",
    "yprop_4_1",
]
CTR23 = {
    44956: "abalone",
    44957: "airfoil_self_noise",
    44958: "auction_verification",
    44959: "concrete_strength",
    44963: "physiochemical_protein",
    44964: "superconductivity",
    44965: "geographical_origin_of_music",
    44966: "solar_flare",
    44969: "naval_propulsion_plant",
    44971: "white_wine",
    44972: "red_wine",
    44973: "grid_stability",
    44974: "video_transcoding",
    44975: "wave_energy",
    44976: "sarcos",
    44977: "california_housing",
    44978: "cpu_activity",
    44980: "kin8nm",
    44981: "pumadyn32nh",
    44983: "miami_housing",
    44984: "cps88wages",
    44987: "socmob",
    44989: "kings_county",
    44990: "brazilian_houses",
    44992: "fps_benchmark",
    44993: "health_insurance",
    45012: "fifa",
    41021: "Moneyball",
    44960: "energy_efficiency",
    44962: "forest_fires",
    44967: "student_performance",
    44970: "QSAR_fish_toxicity",
    44994: "cars",
    45402: "space_ga",
}


TABBENCH = {
    "Bike_Sharing_Demand": "reg_num",
    "elevators": "reg_num",
    "house_16H": "reg_num",
    "pol": "reg_num",
    "sulfur": "reg_num",
    "Airlines_DepDelay_1M": "reg_cat",
    "Allstate_Claims_Severity": "reg_cat",
    "Mercedes_Benz_Greener_Manufacturing": "reg_cat",
    "SGEMM_GPU_kernel_performance": "reg_cat",
    "analcatdata_supreme": "reg_cat",
    "particulate-matter-ukair-2017": "reg_cat",
    "seattlecrime6": "reg_cat",
    "topo_2_1": "reg_cat",
    "visualizing_soil": "reg_cat",
}
AMLB = {
    546: "sensory",
    550: "quake",
    4549: "Buzzinsocialmedia_Twitter",
    41540: "black_friday",
    41980: "SAT11_HAND_runtime",
    42563: "house_prices_nominal",
    42705: "Yolanda",
    42724: "OnlineNewsPopularity",
    42727: "colleges",
    43071: "MIP_2016",
}
MAXROWS = 20000


def get(u, t=120):
    """Content of a web address."""
    for i in range(4):
        try:
            return urllib.request.urlopen(
                urllib.request.Request(u, headers={"User-Agent": "python"}), timeout=t
            ).read()
        except Exception:
            if i == 3:
                raise
            time.sleep(3)


def encode(df):
    """Numerical inputs. Categories and dates are represented by integers, and missing values by the median."""
    import pandas as pd

    o = []
    for c in df.columns:
        s = df[c]
        if s.dtype == bool:
            s = s.astype(float)
        elif not pd.api.types.is_numeric_dtype(s):
            k = pd.Series(["missing" if pd.isna(v) else str(v) for v in s], index=s.index)
            s = k.map({v: i for i, v in enumerate(sorted(k.unique()))}).astype(float)
        s = s.astype(float)
        o.append(s.fillna(s.median() if s.notna().any() else 0.0).to_numpy())
    return np.column_stack(o)


BNG = {"BNG_breastTumor": 1201, "BNG_lowbwt": 1193, "BNG_echoMonths": 1199, "bodyfat": 560}


def fetch_openml():
    """The other ten tuning data sets."""
    import pandas as pd

    for name in OPENML:
        f = os.path.join(paths.DATA, f"tuning_{name}.npz")
        if os.path.exists(f):
            continue
        if name in BNG:
            d = json.loads(get(f"https://www.openml.org/api/v1/json/data/{BNG[name]}"))[
                "data_set_description"
            ]
            df = pd.read_parquet(io.BytesIO(get(d["parquet_url"], 600)))
            m = 30000
        else:
            df = pd.read_csv(
                io.BytesIO(
                    get(
                        f"https://huggingface.co/datasets/inria-soda/tabular-benchmark/resolve/main/reg_num/{name}.csv",
                        900,
                    )
                )
            )
            m = MAXROWS
        X = np.column_stack(
            [
                (
                    df[c].cat.codes.to_numpy(float)
                    if str(df[c].dtype) == "category"
                    else df[c].to_numpy(float)
                )
                for c in df.columns[:-1]
            ]
        )
        y = df.iloc[:, -1].to_numpy(float)
        r = (
            np.arange(len(y))
            if name in BNG and len(y) <= m
            else np.random.RandomState(0).permutation(len(y))[:m]
        )
        np.savez_compressed(f, X=X[r], y=y[r])
        print(name, len(y), X.shape[1], flush=True)


def fetch_tuning():
    """Tuning data sets."""
    import pandas as pd

    fetch_openml()
    for i, name in CTR23.items():
        f = os.path.join(paths.DATA, f"tuning_{name}.npz")
        if os.path.exists(f):
            continue
        d = json.loads(get(f"https://www.openml.org/api/v1/json/data/{i}"))["data_set_description"]
        tgt = d["default_target_attribute"]
        df = pd.read_parquet(io.BytesIO(get(d["parquet_url"], 600)))
        n = len(df)
        ig = d.get("ignore_attribute") or []
        ig = [ig] if isinstance(ig, str) else ig
        y = pd.to_numeric(df[tgt]).to_numpy(float)
        X = encode(df.drop(columns=[tgt] + [c for c in ig if c in df]))
        ok = np.isfinite(y)
        X, y = X[ok], y[ok]
        r = np.random.default_rng(0).permutation(len(y))[:MAXROWS]
        np.savez_compressed(f, X=X[r].astype(np.float32), y=y[r], n=n, openml=i)
        print(name, n, X.shape[1], len(np.unique(y)), flush=True)


def fetch_evaluation_sets():
    """Evaluation data sets of TabBench and the AutoML benchmark."""
    import pandas as pd

    def keep(name, X, y):
        ok = np.isfinite(y)
        X, y = X[ok], y[ok]
        r = np.random.default_rng(0).permutation(len(y))[:MAXROWS]
        np.savez_compressed(
            os.path.join(paths.DATA, f"evaluation_{name}.npz"),
            X=X[r].astype(np.float32),
            y=y[r],
            n=len(y),
        )
        print(name, len(y), X.shape[1], len(np.unique(y[r])), flush=True)

    for name, d in TABBENCH.items():
        if os.path.exists(os.path.join(paths.DATA, f"evaluation_{name}.npz")):
            continue
        df = pd.read_csv(
            io.BytesIO(
                get(
                    f"https://huggingface.co/datasets/inria-soda/tabular-benchmark/resolve/main/{d}/{name}.csv",
                    900,
                )
            )
        )
        keep(name, encode(df.iloc[:, :-1]), pd.to_numeric(df.iloc[:, -1]).to_numpy(float))
    for i, name in AMLB.items():
        if os.path.exists(os.path.join(paths.DATA, f"evaluation_{name}.npz")):
            continue
        d = json.loads(get(f"https://www.openml.org/api/v1/json/data/{i}"))["data_set_description"]
        tgt = d["default_target_attribute"]
        df = pd.read_parquet(io.BytesIO(get(d["parquet_url"], 900)))
        ig = d.get("ignore_attribute") or []
        ig = [ig] if isinstance(ig, str) else ig
        keep(
            name,
            encode(df.drop(columns=[tgt] + [c for c in ig if c in df])),
            pd.to_numeric(df[tgt]).to_numpy(float),
        )


def load(name, seed=0, n=1500, m=2000):
    """Record of at most n cases and at most m test cases. The outcome is divided by its standard deviation in the record."""
    z = np.load(os.path.join(paths.DATA, name + ".npz"))
    X, y = np.asarray(z["X"], float), np.asarray(z["y"], float)
    r = np.random.default_rng([seed, 3]).permutation(len(y))
    a = min(n, int(0.67 * len(y)))
    b = min(m, len(y) - a)
    Xa, Xb = X[r[:a]], X[r[a : a + b]]
    ok = Xa.std(0) > 0
    s = y[r[:a]].std()
    return Xa[:, ok], y[r[:a]] / s, Xb[:, ok], y[r[a : a + b]] / s


if __name__ == "__main__":
    fetch_tuning()
    fetch_evaluation_sets()
