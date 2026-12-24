# Galton board recalibration

Code for the recalibration of probabilistic forecasts with learned Galton boards. The repository contains the method, the comparison methods and the scripts of the experiments. Data and results are not included, because the scripts download the public data and write the results.

## Installation

Python 3.13 and the packages in `requirements.txt` are required.

```
pip install -r requirements.txt
```

## Use of the learned board

```python
from board import board

Q_new_recalibrated = board(X, y, Q, X_new, Q_new)
```

`X` and `y` are the inputs and outcomes of the past cases, and `Q` holds the past forecasts as 99 quantiles at the probabilities 1% to 99%, one row per case. `X_new` and `Q_new` are the inputs and forecasts of the new cases. With `full=True`, the function also returns the probability of a right turn at all 210 pins for every new case.

## Experiments

All commands start in the folder `code`.

```
cd code
python run_analyses.py          # data, forecasts and all experiments
python summarize.py             # tables of the results as CSV files
python slot_information.py      # missed information of every forecaster and data set
python pin_checks.py            # comparison of the fitted boards with the unique boards
python check_theory.py          # numerical check of the properties of the board
```

Single stages can be selected, for example `python run_analyses.py data forecasts benchmark`.

| Stage | Experiment |
|---|---|
| `data` | Download and preparation of the public data |
| `forecasts` | Ten forecasters on 24 data sets |
| `benchmark` | Fourteen recalibration methods |
| `components` | Components of the board |
| `record` | Length of the record |
| `simulation`, `recovery` | Simulated forecasters with a known miscalibration |
| `influenza` | US influenza forecasts |
| `california` | Map of the house prices in California |
| `published` | Published versions of Cal-PIT and GP-beta |

The parameters of the board were tuned on 44 further data sets. The tuning needs the forecasts of the tuning data sets, and each tree of the board uses a random subset of 80% of the inputs in this comparison.

```
python make_forecasts.py tuning_abalone tuning_cars     # names of the files in data/ without .npz
python tuning.py
```

The environment variable `GALTON_JOBS` sets the number of parallel processes, and `GALTON_DATA`, `GALTON_RESULTS` and `GALTON_CACHE` set the folders. TabPFN downloads its weights at the first use.

## Files

| File | Content |
|---|---|
| `board.py` | The learned Galton board |
| `recalibration.py`, `isotonic.py` | The comparison methods |
| `forecasters.py`, `make_forecasts.py` | The ten forecasters |
| `data_sets.py`, `download_influenza.py` | Public data |
| `evaluation.py` | Scores, coverage and patterns of the leans |
| `influenza.py`, `simulation.py`, `tuning.py` | Influenza forecasts, simulations and tuning |
| `run_analyses.py`, `summarize.py` | All experiments and the summary |
| `slot_information.py`, `pin_checks.py`, `check_theory.py` | Missed information and numerical checks |
| `paths.py` | Folders |

## Data

| Data | Source |
|---|---|
| TabBench | https://huggingface.co/datasets/inria-soda/tabular-benchmark |
| AutoML benchmark, OpenML-CTR23 and further data sets | https://www.openml.org |
| Influenza forecasts and hospital admissions | https://github.com/cdcepi/FluSight-forecast-hub (commit b081bd4) |
