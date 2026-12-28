"""Metrics. Every scale uses only data up to the cutoff of the window being scored."""

import numpy as np
import pandas as pd
from utilsforecast.losses import coverage, mase, scaled_mqloss

from forecast_bench.data import SEASON

QUANTILES = {"q025": 0.025, "q100": 0.1, "q500": 0.5, "q900": 0.9, "q975": 0.975}
METRICS = ["mase", "sql", "cov80", "cov95"]
# The cutoff is the last step known when the forecast was made.
KEYS = ["unique_id", "window", "cutoff"]
HORIZON_BUCKETS = {"1-12": (1, 12), "13-24": (13, 24), "25-48": (25, 48)}


def attach_actuals(forecasts: pd.DataFrame, actual: pd.DataFrame) -> pd.DataFrame:
    """Join forecasts to actuals, failing unless they cover exactly the same rows."""
    keys = ["unique_id", "window", "ds"]
    if forecasts.duplicated(keys).any():
        raise ValueError("duplicate forecast rows")
    merged = actual.merge(forecasts, on=keys, how="outer", indicator=True)
    if not (merged["_merge"] == "both").all():
        raise ValueError("forecasts and actuals do not cover the same rows")
    if not np.isfinite(merged[list(QUANTILES)].to_numpy()).all():
        raise ValueError("forecasts contain missing or infinite values")
    return merged.drop(columns="_merge")


def score(scored: pd.DataFrame, full: pd.DataFrame) -> pd.DataFrame:
    """One row of metrics per series and window.

    `scored` has actuals and quantile columns; `full` is the complete data. utilsforecast
    drops every row of `full` after each window's cutoff before it computes the scale.
    """
    # Scored rows are renamed so the interval columns match what `coverage` looks for.
    df = scored.rename(
        columns={"q025": "m-lo-95", "q100": "m-lo-80", "q900": "m-hi-80", "q975": "m-hi-95"}
    ).rename(columns={"q500": "m"})
    columns = ["m-lo-95", "m-lo-80", "m", "m-hi-80", "m-hi-95"]
    train = full[["unique_id", "ds", "y"]].sort_values(["unique_id", "ds"])
    keys = ["unique_id", "cutoff"]
    parts = {
        "mase": mase(df, ["m"], SEASON, train),
        "sql": scaled_mqloss(df, {"m": columns}, np.array(list(QUANTILES.values())), SEASON, train),
        "cov80": coverage(df, ["m"], 80),
        "cov95": coverage(df, ["m"], 95),
    }
    out = df[KEYS].drop_duplicates()
    for name, part in parts.items():
        out = out.merge(part.rename(columns={"m": name}), on=keys, validate="1:1")
    if not np.isfinite(out[METRICS].to_numpy()).all():
        raise ValueError("a metric is not finite; a series may have a zero seasonal scale")
    return out.sort_values(KEYS, ignore_index=True)


def score_by_horizon(scored: pd.DataFrame, full: pd.DataFrame) -> pd.DataFrame:
    """Same metrics, split into the horizon buckets."""
    step = scored["ds"] - scored["cutoff"]
    parts = [
        score(scored[step.between(lo, hi)], full).assign(steps=name)
        for name, (lo, hi) in HORIZON_BUCKETS.items()
    ]
    return pd.concat(parts, ignore_index=True)


def bootstrap_ci(per_series: np.ndarray, n_boot: int = 5000, seed: int = 0) -> tuple[float, float]:
    """95% interval for the mean, resampling whole series."""
    rng = np.random.default_rng(seed)
    values = np.asarray(per_series, dtype=float)
    # Steps within a series are related, so resampling them would make the interval too narrow.
    picks = rng.integers(0, len(values), size=(n_boot, len(values)))
    lo, hi = np.quantile(values[picks].mean(axis=1), [0.025, 0.975])
    return float(lo), float(hi)


def crossing_rate(forecasts: pd.DataFrame) -> float:
    """Share of rows whose predicted quantiles are out of order."""
    values = forecasts[list(QUANTILES)].to_numpy()
    # A small tolerance ignores rounding in the stored forecasts.
    tolerance = 1e-4 * np.abs(values).max(axis=1, keepdims=True)
    return float((np.diff(values, axis=1) < -tolerance).any(axis=1).mean())
