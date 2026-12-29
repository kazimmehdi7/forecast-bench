# forecast-bench

[![CI](https://github.com/kazimmehdi7/forecast-bench/actions/workflows/ci.yml/badge.svg)](https://github.com/kazimmehdi7/forecast-bench/actions/workflows/ci.yml)

**When do deep models beat simple forecasts on hourly data, and what do they cost?**

This project compares four simple models with three deep learning models on the M4 Hourly
dataset. Every model forecasts the same series, the same windows and the same steps, and is scored
on accuracy, honest uncertainty and compute time.

## Answer

On this small run, NHITS and PatchTST had the lowest average errors for far less compute than AutoARIMA,
but with 20 series and one seed their lead over AutoARIMA is not conclusive. Their gain came from series
with a strong weekly pattern, and on those series simply repeating last week scored even better.

> **Preliminary.** This is the 20-series development run. The full run (300 series, three seeds) has
> not been run.

## Results

20 series, 4 test windows of 48 steps, one seed. Lower is better for MASE and scaled quantile loss.
Brackets are 95% bootstrap intervals over series.

| Model | MASE | Scaled quantile loss | 80% coverage | 95% coverage | Beats SeasonalNaive | Fit time |
|---|---|---|---|---|---|---|
| SeasonalNaive | 1.19 [1.00, 1.36] | 0.32 [0.28, 0.37] | 86% | 94% | - | < 1 s |
| WeeklyNaive | 2.14 [1.21, 3.20] | 0.48 [0.32, 0.67] | 88% | 96% | 45% of series | < 1 s |
| AutoETS | 2.12 [1.47, 2.89] | 1.01 [0.47, 1.94] | 69% | 80% | 35% of series | 61 s |
| AutoARIMA | 1.10 [0.93, 1.27] | 0.28 [0.24, 0.33] | 85% | 94% | 65% of series | 4,618 s |
| LSTM | 1.21 [0.87, 1.63] | 0.29 [0.21, 0.40] | 75% | 91% | 60% of series | 304 s |
| **NHITS** | **0.92** [0.69, 1.19] | **0.22** [0.17, 0.29] | 67% | 86% | 70% of series | 29 s |
| PatchTST | 0.99 [0.75, 1.28] | 0.24 [0.18, 0.31] | 82% | 94% | 80% of series | 91 s |

- **Is the lead real?** Paired by series, NHITS beats SeasonalNaive on scaled quantile loss by 0.10
  [0.01, 0.18]. Its lead over AutoARIMA, 0.06 [-0.03, 0.14], could be chance. On MASE, no deep model
  has a clear lead over SeasonalNaive or AutoARIMA.
- **Are the intervals honest?** PatchTST, AutoARIMA and SeasonalNaive are close to their targets. WeeklyNaive's
  are a little too wide. NHITS
  is the most accurate model but its intervals are too narrow.
- **What does it cost?** Fit time covers all four windows, on 4 Intel Xeon cores at 2.30 GHz without a
  GPU. For the simple models it is the sum over single-core fits. The deep models could use all four
  cores, so their cost in core-seconds is up to four times higher. Tuning took a further 90 s for NHITS,
  461 s for PatchTST and 839 s for LSTM.

No fit failed or timed out. Every table is in [`results/dev/tables.md`](results/dev/tables.md).

![Accuracy of each model with 95% intervals](results/dev/plots/accuracy.png)

![Accuracy against compute time](results/dev/plots/cost.png)

## Method

### Data

[M4 Hourly](https://datasets-nixtla.s3.amazonaws.com/m4-hourly.parquet) has 414 hourly series.
The checks on load found 169 series with 748 steps and 245 with 1,008 steps, and no missing steps,
duplicates, missing values or constant series. The sampled series IDs are saved in
[`configs/`](configs).

### Models

| Group | Models | How they are fitted |
|---|---|---|
| Simple | SeasonalNaive, WeeklyNaive, AutoETS, AutoARIMA | Refitted on each series before every test window |
| Deep | LSTM, NHITS, PatchTST | One model for all series, trained once before the first test window |

SeasonalNaive repeats the last day and WeeklyNaive repeats the last week. AutoETS and AutoARIMA use a
24-hour season. WeeklyNaive was added after the first results showed that the other simple models could
not see weekly patterns.

The difference in fitting matters. Simple models use the newest data to update their parameters. Deep models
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

### Context length

All three deep models did best with 168 hours of context, on validation and on test data. A full week
lets them see the weekly pattern, while 48 hours does not.
[See the plot](results/dev/plots/contexts.png).

## Where each model fails

The clearest split is between series that repeat more strongly week to week and series that repeat more
strongly day to day, measured on training data. This was explored after seeing the results, so it is a
lead to test on the full run and not a confirmed finding.

| MASE | SeasonalNaive | WeeklyNaive | AutoETS | AutoARIMA | LSTM | NHITS | PatchTST |
|---|---|---|---|---|---|---|---|
| Weekly pattern stronger (10 series) | 1.17 | **0.64** | 1.33 | 1.12 | 0.92 | 0.73 | 0.78 |
| Daily pattern stronger (10 series) | 1.20 | 3.63 | 2.91 | **1.08** | 1.50 | 1.10 | 1.19 |

Using WeeklyNaive on the first group and SeasonalNaive on the second would average 0.92, the same as
NHITS. The deep models' real advantage here is that they handle both groups without being told which is
which.

- **SeasonalNaive** repeats yesterday, so it misses weekly patterns. Its error grows with the horizon.
- **WeeklyNaive** wins 6 of the 20 series, more than any other model, but is very poor on series with no
  weekly pattern (MASE above 5 on H172, H254, H267 and H289).
- **AutoETS** fails badly on a few series (MASE above 4 on H254, H267 and H289), and its intervals are
  too narrow.
- **AutoARIMA** is steady but slow, and also misses weekly patterns.
- **LSTM** varies most between series. It has the worst score of any model on H291 (MASE 4.39).
- **NHITS** is overconfident: 67% coverage for its 80% interval. In 13% of its forecasts the predicted
  quantiles are out of order.
- **PatchTST** has the best calibrated intervals of the deep models. It fails on the same series as the
  others: H256 and H291, where repeating yesterday is hard to beat.

## Limits

- One dataset, hourly data only.
- This run has 20 series and one seed, so the effect of the random seed is unknown.
- AutoETS and AutoARIMA only use a 24-hour season. A statistical model with both a daily and a weekly
  season is not included, and it could remove more of the deep models' advantage.
- A small tuning budget. The chosen settings were still improving close to the 1,000-step limit, so the
  deep models may be undertrained.
- M4 is a public benchmark, not real business data.
- Statistical models refit at every window and deep models do not.
- The results do not show what works for forecasting in general.

## How to run

You need Python 3.12.

```bash
git clone https://github.com/kazimmehdi7/forecast-bench.git
cd forecast-bench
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
  models.py      the seven models and how they are fitted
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
