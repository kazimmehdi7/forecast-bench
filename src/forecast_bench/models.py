"""Model definitions and forecasting. Nothing here ever receives the values it is scored on."""

import os
import signal
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np
import pandas as pd

from forecast_bench.data import HORIZON, SEASON, VAL_WINDOW, history

SIMPLE = ["SeasonalNaive", "WeeklyNaive", "AutoETS", "AutoARIMA"]
DEEP = ["LSTM", "NHITS", "PatchTST"]
LEVELS = [80, 95]
# Our quantile names, and the matching StatsForecast outputs. An 80% interval runs from the 10%
# to the 90% quantile, and a 95% interval from the 2.5% to the 97.5% quantile.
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

    if name == "WeeklyNaive":
        # Repeats last week, so a simple model can also use a weekly pattern.
        return models.SeasonalNaive(season_length=7 * SEASON)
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
    # The models only receive rows from before the window, so they cannot see its values.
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


def _keep_best_weights():
    """NeuralForecast stops early but keeps the last weights, so restore the best ones."""
    import torch
    from pytorch_lightning.callbacks import Callback

    class KeepBestWeights(Callback):
        best_loss, best_step, best_state = float("inf"), 0, None

        def on_validation_end(self, trainer, module):
            loss = trainer.callback_metrics.get("ptl/val_loss")
            if trainer.sanity_checking or loss is None or not torch.isfinite(loss):
                return
            if float(loss) < self.best_loss:
                self.best_loss, self.best_step = float(loss), trainer.global_step
                self.best_state = {k: v.detach().clone() for k, v in module.state_dict().items()}

        def on_train_end(self, trainer, module):
            if self.best_state is not None:
                module.load_state_dict(self.best_state)

    return KeepBestWeights()


def _deep_model(name: str, context: int, seed: int, params: dict, train: dict, callback):
    from neuralforecast import models
    from neuralforecast.losses.pytorch import MQLoss

    size = params["size"]
    sizes = {
        "LSTM": {"encoder_hidden_size": size, "decoder_hidden_size": size, "scaler_type": "robust"},
        "NHITS": {"mlp_units": [[size, size]] * 3, "scaler_type": "robust"},
        # PatchTST normalises each input window itself (RevIN).
        "PatchTST": {"hidden_size": size, "linear_hidden_size": 2 * size},
    }
    return getattr(models, name)(
        h=HORIZON,
        input_size=context,
        loss=MQLoss(level=LEVELS),
        learning_rate=params["learning_rate"],
        # The same schedule for all three. Turning decay off (-1) also crashes with torch 2.16.
        num_lr_decays=3,
        random_seed=seed,
        max_steps=train["max_steps"],
        val_check_steps=train["val_check_steps"],
        early_stop_patience_steps=train["patience"],
        batch_size=train["batch_size"],
        windows_batch_size=train["windows_batch_size"],
        alias=name,
        callbacks=[callback],
        devices=1,
        logger=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        **sizes[name],
    )


def forecast_deep(
    name: str,
    df: pd.DataFrame,
    windows: tuple[int, ...],
    context: int,
    seed: int,
    params: dict,
    train: dict,
) -> tuple[pd.DataFrame, dict]:
    """Train once on the data before the first test window, then forecast each window.

    The validation block (the last 48 training steps) only controls early stopping.
    Later windows give the model newer inputs but never update its weights.
    """
    from neuralforecast import NeuralForecast

    model = _deep_model(name, context, seed, params, train, _keep_best_weights())
    # Each series is standardised with statistics from the data passed in, so its loss does not
    # depend on its units. `predict` recomputes them from the known history only.
    forecaster = NeuralForecast([model], freq=1, local_scaler_type="standard")
    start = time.perf_counter()
    forecaster.fit(history(df, VAL_WINDOW + 1), val_size=HORIZON)
    fitted = time.perf_counter()
    # NeuralForecast trains a copy of the model, so read the results from that copy.
    trained = forecaster.models[0]
    keep_best = next(c for c in trained.trainer_kwargs["callbacks"] if hasattr(c, "best_state"))
    if not np.isfinite(keep_best.best_loss):
        raise RuntimeError(f"{name}: training never reached a finite validation loss")
    frames = [forecaster.predict(df=history(df, w)).assign(window=w) for w in windows]
    done = time.perf_counter()
    columns = {f"{name}-{c}": q for q, c in STAT_COLUMNS.items()} | {f"{name}-median": "q500"}
    forecast = pd.concat(frames, ignore_index=True).rename(columns=columns)
    info = {
        "fit_s": fitted - start,
        "predict_s": done - fitted,
        "best_step": keep_best.best_step,
        "best_val_loss": keep_best.best_loss,
        "n_parameters": sum(p.numel() for p in trained.parameters() if p.requires_grad),
        "fallbacks": [],
    }
    return forecast[["unique_id", "ds", "window", *STAT_COLUMNS]], info
