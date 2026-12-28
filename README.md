# forecast-bench

[![CI](https://github.com/kazimmehdi7/New_Project/actions/workflows/ci.yml/badge.svg)](https://github.com/kazimmehdi7/New_Project/actions/workflows/ci.yml)

**When do deep models beat simple forecasts on hourly data, and what do they cost?**

This project compares three statistical models with three deep learning models on the M4 Hourly
dataset. Every model forecasts the same series, the same windows and the same steps, and is scored
on accuracy, honest uncertainty and compute time.

## Answer

> **Not available yet.** The first small run (20 series, one seed) is in progress. The answer will
> be written from its results, and simple models winning would be a perfectly good answer.

## Results

| Run | Series | Seeds | Status |
|---|---|---|---|
| Development | 20 | 1 | In progress |
| Full | 300 | 3 | Not run |

The results table and plots will appear here. No number is shown until it comes from a saved run.

## Method

### Data

[M4 Hourly](https://datasets-nixtla.s3.amazonaws.com/m4-hourly.parquet) has 414 hourly series.
The checks on load found 169 series with 748 steps and 245 with 1,008 steps, and no missing steps,
duplicates, missing values or constant series. The sampled series IDs are saved in
[`configs/`](configs).

### Models

| Group | Models | How they are fitted |
|---|---|---|
| Simple | SeasonalNaive, AutoETS, AutoARIMA | Refitted on each series before every test window |
| Deep | LSTM, NHITS, PatchTST | One model for all series, trained once before the first test window |

This difference matters. Simple models use the newest data to update their parameters. Deep models
see the newest data as input but never update their weights.

Every model predicts the median with 80% and 95% intervals. The deep models learn these directly
with multi-quantile loss. The simple models use a normal forecast distribution.

### Splits

```text
|---------------- training ----------------|- validation -|- test 1 -|- test 2 -|- test 3 -|- test 4 -|
                                               48 steps     48 steps   48 steps   48 steps   48 steps
```

The validation block is used only for early stopping, tuning and choosing the context length.

### Tuning

Each deep model gets the same budget: four trials (two learning rates and two sizes) at a context
length of 168. The best trial is then trained with context lengths of 48, 168 and 336, and the
length with the lowest validation loss is reported as the main result. Every trial is saved.

### Metrics

| Metric | What it shows |
|---|---|
| MASE | Error of the median forecast, divided by the seasonal naive error on past data |
| Scaled quantile loss | Quality of the whole forecast range, on the same scale |
| Coverage | Share of actual values inside the 80% and 95% intervals |
| Fit and forecast time | Compute cost, with the hardware named |

The 95% intervals on the scores come from a bootstrap that resamples whole series, because steps
within one series are not independent.

### Protection against leakage

- The MASE scale is computed separately for each window, from data before that window.
- Scaling for the deep models never uses test data.
- Tuning jobs store no test forecasts, so they cannot influence a choice.
- Tests replace the test values with nonsense and check that the forecasts do not change.
- A fit that fails or times out falls back to SeasonalNaive and is recorded, never dropped.

## Where each model fails

Not available yet. This section will be written from the results.

## Limits

- One dataset, hourly data only.
- A small tuning budget. Larger searches could improve the deep models.
- M4 is a public benchmark, not real business data.
- Statistical models refit at every window and deep models do not.
- The results do not show what works for forecasting in general.

## How to run

You need Python 3.12.

```bash
git clone https://github.com/kazimmehdi7/New_Project.git
cd New_Project
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

Run the tests (CPU only):

```bash
pytest
```

Run the small experiment. The data downloads on first use:

```bash
python -m forecast_bench run --config configs/dev.yaml
```

Rebuild the tables and plots from saved forecasts, without training:

```bash
python -m forecast_bench report --config configs/dev.yaml
```

If a run stops, start the same command again. Finished jobs are skipped. The full run uses
`configs/full.yaml` and needs a GPU: see [`notebooks/kaggle_run.ipynb`](notebooks/kaggle_run.ipynb).

## Repository layout

```text
src/forecast_bench/
  data.py        download, checks, sampling and splits
  models.py      the six models and how they are fitted
  evaluate.py    metrics and bootstrap intervals
  report.py      tables and plots from saved forecasts
  cli.py         command line and resumable runner
tests/           leakage, metric and end-to-end tests
configs/         experiment settings and sampled series IDs
notebooks/       GPU run on Kaggle
results/         saved forecasts, metrics and plots
```

## Data credit

The data comes from the [M4 competition](https://github.com/Mcompetitions/M4-methods), in the
version hosted by [Nixtla](https://github.com/Nixtla). The models come from Nixtla's
StatsForecast and NeuralForecast libraries.

Released under the [MIT licence](LICENSE).

Built by Kazim Mehdi
