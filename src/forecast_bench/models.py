"""Model definitions and forecasting. Nothing here ever receives the values it is scored on."""

import os
import signal
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np
import pandas as pd

from forecast_bench.data import HORIZON, SEASON, history

SIMPLE = ["SeasonalNaive", "AutoETS", "AutoARIMA"]
DEEP = ["LSTM", "NHITS", "PatchTST"]
LEVELS = [80, 95]
STAT_COLUMNS = {
    "q025": "lo-95",
    "q100": "lo-80",
    "q500": "mean",
    "q900": "hi-80",
    "q975": "hi-95",
}


class FitTimeout(BaseException):
    """Derives from BaseException so model code that catches Exception cannot swallow it."""


def _on_alarm(signum, frame):
    raise FitTimeout


def _stat_model(name: str):
    from statsforecast import models

    return getattr(models, name)(season_length=SEASON)


def _fit_predict(name: str, y: np.ndarray) -> tuple[dict, float, float]:
    model = _stat_model(name)
    start = time.perf_counter()
    model.fit(y)
    fitted = time.perf_counter()
    out = model.predict(h=HORIZON, level=LEVELS)
    # The forecast distribution is normal, so its mean is also its median.
    pred = {q: np.asarray(out[column], dtype=float) for q, column in STAT_COLUMNS.items()}
    if not all(np.isfinite(values).all() for values in pred.values()):
        raise ValueError("non-finite forecast")
    return pred, fitted - start, time.perf_counter() - fitted


def _simple_task(task: tuple) -> tuple[pd.DataFrame, dict]:
    """Fit one series. On a failure or timeout, use SeasonalNaive and record it."""
    name, uid, y, last_step, timeout = task
    start = time.perf_counter()
    problem = None
    signal.signal(signal.SIGALRM, _on_alarm)
    signal.setitimer(signal.ITIMER_REAL, timeout)
    try:
        pred, fit_s, predict_s = _fit_predict(name, y)
    except FitTimeout:
        problem = f"timeout after {timeout}s"
    except Exception as error:
        problem = f"{type(error).__name__}: {error}"
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
    if problem:
        fit_s, predict_s = time.perf_counter() - start, 0.0
        pred, _, _ = _fit_predict("SeasonalNaive", y)
    frame = pd.DataFrame(
        {"unique_id": uid, "ds": np.arange(last_step + 1, last_step + 1 + HORIZON), **pred}
    )
    return frame, {"unique_id": uid, "fit_s": fit_s, "predict_s": predict_s, "problem": problem}


def forecast_simple(
    name: str, df: pd.DataFrame, window: int, timeout: float, workers: int
) -> tuple[pd.DataFrame, dict]:
    """Refit a statistical model on all data before `window` and forecast it."""
    known = history(df, window)
    tasks = [
        (name, uid, g["y"].to_numpy(dtype=float), int(g["ds"].iloc[-1]), timeout)
        for uid, g in known.groupby("unique_id")
    ]
    # One maths thread per worker, so that per-series timings are comparable.
    for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(variable, "1")
    start = time.perf_counter()
    if workers == 1:
        results = [_simple_task(task) for task in tasks]
    else:
        with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
            results = list(pool.map(_simple_task, tasks))
    logs = [log for _, log in results]
    info = {
        "fit_s": sum(log["fit_s"] for log in logs),
        "predict_s": sum(log["predict_s"] for log in logs),
        "wall_s": time.perf_counter() - start,
        "fallbacks": [
            {"unique_id": log["unique_id"], "window": window, "reason": log["problem"]}
            for log in logs
            if log["problem"]
        ],
    }
    return pd.concat([frame for frame, _ in results]).assign(window=window), info
