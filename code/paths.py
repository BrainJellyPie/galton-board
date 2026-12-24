"""Folders for the data, the results and the intermediate files."""

import os

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(v, "1")
os.environ.setdefault("TABPFN_DISABLE_TELEMETRY", "1")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
ROOT = os.path.relpath(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA = os.environ.get("GALTON_DATA", os.path.join(ROOT, "data"))
RESULTS = os.environ.get("GALTON_RESULTS", os.path.join(ROOT, "results"))
CACHE = os.environ.get("GALTON_CACHE", os.path.join(ROOT, "cache"))
for d in (DATA, RESULTS, CACHE):
    os.makedirs(d, exist_ok=True)
