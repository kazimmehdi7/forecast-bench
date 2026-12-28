# Results: 20 series, 1 deep model seed(s)

Hardware: no GPU, 4 x Intel(R) Xeon(R) Processor @ 2.30GHz

Series won by each model (lowest MASE): SeasonalNaive 3, WeeklyNaive 6, AutoETS 1, AutoARIMA 5, LSTM 1, NHITS 4, PatchTST 0

Fallbacks and timeouts: 0

## Summary

| model | context | mase | mase_lo | mase_hi | mase_seed_sd | sql | sql_lo | sql_hi | sql_seed_sd | mase_median | cov80 | cov95 | beats_naive | fit_s | predict_s | tuning_s | crossing | fallbacks |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SeasonalNaive | all | 1.185 | 1.003 | 1.359 | - | 0.324 | 0.282 | 0.370 | - | 1.257 | 0.856 | 0.943 | - | 0.007 | 0.059 | 0.000 | 0.000 | 0 |
| WeeklyNaive | all | 2.136 | 1.210 | 3.205 | - | 0.485 | 0.320 | 0.671 | - | 1.129 | 0.880 | 0.961 | 0.450 | 0.005 | 0.048 | 0.000 | 0.000 | 0 |
| AutoETS | all | 2.119 | 1.473 | 2.887 | - | 1.010 | 0.467 | 1.935 | - | 1.512 | 0.686 | 0.796 | 0.350 | 60.840 | 0.166 | 0.000 | 0.000 | 0 |
| AutoARIMA | all | 1.101 | 0.928 | 1.272 | - | 0.285 | 0.238 | 0.333 | - | 1.068 | 0.846 | 0.937 | 0.650 | 4617.848 | 0.294 | 0.000 | 0.000 | 0 |
| LSTM | 168 | 1.206 | 0.873 | 1.635 | - | 0.292 | 0.209 | 0.396 | - | 1.029 | 0.754 | 0.908 | 0.600 | 304.465 | 0.095 | 839.442 | 0.016 | 0 |
| NHITS | 168 | 0.918 | 0.688 | 1.190 | - | 0.225 | 0.172 | 0.285 | - | 0.799 | 0.671 | 0.860 | 0.700 | 28.632 | 0.132 | 90.179 | 0.129 | 0 |
| PatchTST | 168 | 0.985 | 0.746 | 1.275 | - | 0.242 | 0.183 | 0.311 | - | 0.841 | 0.823 | 0.944 | 0.800 | 90.727 | 0.096 | 460.863 | 0.013 | 0 |

## Deep minus simple, paired by series (below 0 favours the deep model)

| deep | simple | mase_diff | mase_lo | mase_hi | sql_diff | sql_lo | sql_hi | series_won_by_deep |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| LSTM | SeasonalNaive | 0.021 | -0.384 | 0.550 | -0.032 | -0.135 | 0.095 | 0.600 |
| LSTM | WeeklyNaive | -0.930 | -2.162 | 0.074 | -0.193 | -0.412 | -0.016 | 0.500 |
| LSTM | AutoETS | -0.912 | -1.846 | -0.060 | -0.718 | -1.692 | -0.116 | 0.700 |
| LSTM | AutoARIMA | 0.106 | -0.286 | 0.611 | 0.007 | -0.092 | 0.130 | 0.550 |
| NHITS | SeasonalNaive | -0.267 | -0.604 | 0.115 | -0.099 | -0.179 | -0.014 | 0.700 |
| NHITS | WeeklyNaive | -1.218 | -2.402 | -0.282 | -0.260 | -0.469 | -0.087 | 0.550 |
| NHITS | AutoETS | -1.201 | -2.079 | -0.460 | -0.785 | -1.736 | -0.215 | 0.800 |
| NHITS | AutoARIMA | -0.183 | -0.513 | 0.175 | -0.060 | -0.140 | 0.025 | 0.600 |
| PatchTST | SeasonalNaive | -0.200 | -0.518 | 0.179 | -0.082 | -0.163 | 0.010 | 0.800 |
| PatchTST | WeeklyNaive | -1.151 | -2.310 | -0.223 | -0.243 | -0.440 | -0.082 | 0.600 |
| PatchTST | AutoETS | -1.133 | -2.022 | -0.349 | -0.768 | -1.729 | -0.188 | 0.800 |
| PatchTST | AutoARIMA | -0.115 | -0.437 | 0.255 | -0.043 | -0.126 | 0.048 | 0.650 |

## MASE by test window

| model | window 1 | window 2 | window 3 | window 4 |
| --- | --- | --- | --- | --- |
| SeasonalNaive | 1.148 | 1.102 | 1.255 | 1.237 |
| WeeklyNaive | 2.155 | 2.062 | 2.326 | 2.002 |
| AutoETS | 2.026 | 2.144 | 2.225 | 2.080 |
| AutoARIMA | 1.117 | 0.965 | 1.167 | 1.153 |
| LSTM | 1.135 | 1.140 | 1.282 | 1.267 |
| NHITS | 0.792 | 0.820 | 1.137 | 0.924 |
| PatchTST | 0.895 | 0.866 | 1.159 | 1.022 |

## Results by forecast step

| model | mase 1-12 | mase 13-24 | mase 25-48 | sql 1-12 | sql 13-24 | sql 25-48 |
| --- | --- | --- | --- | --- | --- | --- |
| SeasonalNaive | 0.934 | 1.022 | 1.393 | 0.273 | 0.293 | 0.365 |
| WeeklyNaive | 2.121 | 2.275 | 2.075 | 0.467 | 0.533 | 0.470 |
| AutoETS | 2.016 | 1.831 | 2.314 | 0.532 | 0.491 | 1.509 |
| AutoARIMA | 0.856 | 1.001 | 1.272 | 0.229 | 0.269 | 0.321 |
| LSTM | 1.182 | 1.314 | 1.165 | 0.276 | 0.332 | 0.279 |
| NHITS | 0.729 | 1.033 | 0.955 | 0.172 | 0.258 | 0.235 |
| PatchTST | 0.806 | 1.049 | 1.044 | 0.205 | 0.263 | 0.250 |

## MASE by stronger pattern in the training data

| stronger pattern | series | SeasonalNaive | WeeklyNaive | AutoETS | AutoARIMA | LSTM | NHITS | PatchTST |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| daily | 10 | 1.203 | 3.630 | 2.912 | 1.080 | 1.495 | 1.103 | 1.186 |
| weekly | 10 | 1.167 | 0.642 | 1.325 | 1.121 | 0.917 | 0.733 | 0.785 |

## Context length

| model | context | val_sql | test_sql | test_mase | chosen |
| --- | --- | --- | --- | --- | --- |
| LSTM | 48 | 0.509 | 0.451 | 1.616 | False |
| LSTM | 168 | 0.284 | 0.292 | 1.206 | True |
| LSTM | 336 | 0.334 | 0.381 | 1.475 | False |
| NHITS | 48 | 0.250 | 0.258 | 1.060 | False |
| NHITS | 168 | 0.180 | 0.225 | 0.918 | True |
| NHITS | 336 | 0.210 | 0.275 | 1.078 | False |
| PatchTST | 48 | 0.448 | 0.386 | 1.389 | False |
| PatchTST | 168 | 0.244 | 0.242 | 0.985 | True |
| PatchTST | 336 | 0.264 | 0.267 | 1.091 | False |

## Tuning trials (first seed only, chosen on validation loss)

| model | context | learning_rate | size | val_sql | chosen |
| --- | --- | --- | --- | --- | --- |
| LSTM | 168 | 0.001 | 64 | 0.400 | False |
| LSTM | 168 | 0.001 | 128 | 0.284 | True |
| LSTM | 168 | 0.0003 | 64 | 0.642 | False |
| LSTM | 168 | 0.0003 | 128 | 0.474 | False |
| NHITS | 168 | 0.001 | 256 | 0.232 | False |
| NHITS | 168 | 0.001 | 512 | 0.180 | True |
| NHITS | 168 | 0.0003 | 256 | 0.324 | False |
| NHITS | 168 | 0.0003 | 512 | 0.254 | False |
| PatchTST | 168 | 0.001 | 64 | 0.244 | True |
| PatchTST | 168 | 0.001 | 128 | 0.301 | False |
| PatchTST | 168 | 0.0003 | 64 | 0.327 | False |
| PatchTST | 168 | 0.0003 | 128 | 0.273 | False |
