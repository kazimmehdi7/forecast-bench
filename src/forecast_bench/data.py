"""Loading, checking, sampling and splitting the M4 Hourly data."""

import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

URL = "https://datasets-nixtla.s3.amazonaws.com/m4-hourly.parquet"
HORIZON = 48  # forecast two days ahead
SEASON = 24  # hourly data repeats daily
N_TEST_WINDOWS = 4
# Window 0 is the validation block; windows 1 to 4 are the test windows.
VAL_WINDOW = 0
TEST_WINDOWS = tuple(range(1, N_TEST_WINDOWS + 1))


def load(path: str | Path = "data/m4-hourly.parquet") -> pd.DataFrame:
    """Read the dataset, downloading it on first use."""
    path = Path(path)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        # Download to a temporary name, so a broken download is never mistaken for the data.
        partial = path.with_suffix(".partial")
        urllib.request.urlretrieve(URL, partial)
        partial.rename(path)
    df = pd.read_parquet(path, columns=["unique_id", "ds", "y"])
    df["unique_id"] = df["unique_id"].astype(str)
    return df.sort_values(["unique_id", "ds"], ignore_index=True)


def quality_report(df: pd.DataFrame) -> dict:
    """Count the problems that would break or bias the experiment."""
    groups = df.groupby("unique_id")
    sizes = groups.size()
    span = groups["ds"].max() - groups["ds"].min() + 1
    unique_steps = groups["ds"].nunique()
    return {
        "n_series": int(len(sizes)),
        "n_rows": int(len(df)),
        "series_lengths": {int(k): int(v) for k, v in sizes.value_counts().sort_index().items()},
        "missing_steps": int((span - unique_steps).sum()),
        "duplicate_rows": int(df.duplicated(["unique_id", "ds"]).sum()),
        "missing_values": int(df["y"].isna().sum()),
        "constant_series": int((groups["y"].nunique() <= 1).sum()),
    }


def sample_ids(df: pd.DataFrame, n: int, seed: int) -> list[str]:
    """Pick n series. The result depends only on the set of IDs, n and the seed."""
    ids = np.sort(df["unique_id"].unique())
    rng = np.random.default_rng(seed)
    return sorted(rng.choice(ids, size=n, replace=False).tolist())


def add_window(df: pd.DataFrame) -> pd.DataFrame:
    """Label each row: -1 for training, 0 for validation, 1 to 4 for the test windows."""
    # Count back from the end of each series, because the series have different lengths.
    steps_from_end = df.groupby("unique_id").cumcount(ascending=False)
    window = N_TEST_WINDOWS - steps_from_end // HORIZON
    return df.assign(window=window.clip(lower=-1))


def history(df: pd.DataFrame, window: int) -> pd.DataFrame:
    """Everything known when forecasting `window`: all rows before it starts."""
    labelled = add_window(df)
    return df[labelled["window"] < window]


def actuals(df: pd.DataFrame, windows: tuple[int, ...]) -> pd.DataFrame:
    """Target rows for the given windows, with the cutoff (last known step)."""
    out = add_window(df)
    out = out[out["window"].isin(windows)].copy()
    out["cutoff"] = out.groupby(["unique_id", "window"])["ds"].transform("min") - 1
    return out.reset_index(drop=True)
