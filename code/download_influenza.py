"""Download of the archived FluSight forecasts and hospital admissions.

Includes the quantile forecasts of weekly hospital admissions, for horizons of 0 to 3 weeks, of every
forecasting system with forecasts for at least 20 weeks in each of two or more seasons.
"""

import os
import paths
import io
import re
import subprocess
import collections
import urllib.request
import time
import numpy as np
import pandas as pd
from concurrent.futures import ThreadPoolExecutor

RAW = "https://raw.githubusercontent.com/cdcepi/FluSight-forecast-hub/"
REPO = "https://github.com/cdcepi/FluSight-forecast-hub"
COMMIT = "b081bd4d2fa6baaf726fd6a80a10bba45578d1a4"


def season(d):
    return int(d[:4]) - (int(d[5:7]) < 8)


def get(u):
    for i in range(6):
        try:
            return urllib.request.urlopen(u, timeout=90).read()
        except Exception:
            if i == 5:
                raise
            time.sleep(2 + 3 * i)


def main():
    tmp = os.path.join(paths.CACHE, "flusight_tree")
    if not os.path.exists(tmp):
        subprocess.run(["git", "init", "-q", tmp], check=True)
        subprocess.run(["git", "-C", tmp, "remote", "add", "origin", REPO], check=True)
        subprocess.run(
            [
                "git",
                "-C",
                tmp,
                "fetch",
                "-q",
                "--filter=blob:none",
                "--depth",
                "1",
                "origin",
                COMMIT,
            ],
            check=True,
        )
    files = subprocess.run(
        ["git", "-C", tmp, "ls-tree", "-r", COMMIT, "--name-only"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.split("\n")
    F = collections.defaultdict(list)
    for f in files:
        m = re.match(r"model-output/([^/]+)/(\d{4}-\d\d-\d\d)-.*\.(csv|parquet)$", f)
        if m:
            F[m[1]].append((m[2], f))
    keep = {
        t: v
        for t, v in F.items()
        if sum(c >= 20 for c in collections.Counter(season(d) for d, _ in v).values()) >= 2
    }
    print(len(keep), "teams", sum(map(len, keep.values())), "files", flush=True)
    LV = np.array([0.01, 0.025] + [round(0.05 * i, 2) for i in range(1, 20)] + [0.975, 0.99])

    def one(a):
        t, f = a
        b = get(RAW + COMMIT + "/" + urllib.request.quote(f))
        d = (
            pd.read_csv(io.BytesIO(b), dtype={"location": str, "output_type_id": str})
            if f.endswith("csv")
            else pd.read_parquet(io.BytesIO(b))
        )
        d = d[(d.target == "wk inc flu hosp") & (d.output_type == "quantile")]
        if not len(d):
            return None
        d = d.assign(
            q=pd.to_numeric(d.output_type_id).round(3),
            location=d.location.astype(str).str.zfill(2),
            horizon=pd.to_numeric(d.horizon).astype(int),
            reference_date=d.reference_date.astype(str).str[:10],
        )
        d = d[d.horizon.between(0, 3)]
        p = d.pivot_table(
            index=["reference_date", "location", "horizon"],
            columns="q",
            values="value",
            aggfunc="first",
        )
        if list(np.round(p.columns.to_numpy(float), 3)) != list(LV):
            return None
        p = p.dropna().reset_index()
        p.insert(0, "team", t)
        return p

    jobs = [(t, f) for t, v in keep.items() for _, f in v]
    out = []
    part = os.path.join(paths.CACHE, "flusight_parsed.pkl")
    if not os.path.exists(part):
        with ThreadPoolExecutor(6) as ex:
            for i, r in enumerate(ex.map(one, jobs)):
                if r is not None:
                    out.append(r)
                if i % 300 == 0:
                    print(i, len(jobs), flush=True)
        pd.concat(out).to_pickle(part)
    d = pd.read_pickle(part)
    Q = d[list(LV)].to_numpy(np.float32)
    tr = pd.read_csv(
        io.BytesIO(get(RAW + COMMIT + "/target-data/target-hospital-admissions.csv")),
        dtype={"location": str},
    )
    tr["date"] = tr.date.astype(str).str[:10]
    V = []
    arch = sorted(
        f
        for f in files
        if re.search(r"target-data-archive/target-hospital-admissions_\d{4}-\d\d-\d\d\.csv$", f)
    )

    def vint(f):
        v = pd.read_csv(io.BytesIO(get(RAW + COMMIT + "/" + f)), dtype={"location": str})
        v["date"] = v.date.astype(str).str[:10]
        v["asof"] = re.search(r"_(\d{4}-\d\d-\d\d)\.csv", f)[1]
        return (
            v[["asof", "date", "location", "value"]].sort_values("date").groupby("location").tail(8)
        )

    with ThreadPoolExecutor(6) as ex:
        V = pd.concat(ex.map(vint, arch))

    def S(s):
        return s.astype(str).to_numpy(dtype="U40")

    np.savez_compressed(
        os.path.join(paths.DATA, "flusight.npz"),
        levels=LV,
        Q=Q,
        team=S(d.team),
        ref=S(d.reference_date),
        loc=S(d.location),
        h=d.horizon.to_numpy(np.int8),
        t_date=S(tr.date),
        t_loc=S(tr.location),
        t_val=tr["value"].to_numpy(float),
        v_asof=S(V["asof"]),
        v_date=S(V["date"]),
        v_loc=S(V.location),
        v_val=V["value"].to_numpy(float),
        sha=COMMIT,
    )
    loc = pd.read_csv(io.BytesIO(get(RAW + COMMIT + "/auxiliary-data/locations.csv")), dtype=str)
    loc.to_csv(os.path.join(paths.DATA, "flusight_locations.csv"), index=False)
    print("saved", Q.shape, len(arch), "vintages", flush=True)


if __name__ == "__main__":
    main()
