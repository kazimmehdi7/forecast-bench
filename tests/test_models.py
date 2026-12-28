from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

from forecast_bench import data, evaluate, models


def corrupt_from(df: pd.DataFrame, window: int) -> pd.DataFrame:
    """Replace every value from the start of `window` onwards."""
    hidden = data.add_window(df)["window"] >= window
    return df.assign(y=df["y"].where(~hidden, 1e6 + df["ds"]))


@pytest.mark.parametrize("name", models.SIMPLE)
def test_simple_forecasts_do_not_depend_on_test_values(toy, name):
    toy = toy[toy["unique_id"] == "S0"]
    clean, _ = models.forecast_simple(name, toy, window=2, timeout=120, workers=1)
    dirty, _ = models.forecast_simple(name, corrupt_from(toy, 2), window=2, timeout=120, workers=1)
    pd.testing.assert_frame_equal(clean, dirty)


def test_seasonal_naive_repeats_the_last_day(toy):
    forecast, info = models.forecast_simple("SeasonalNaive", toy, 1, 60, 1)
    known = data.history(toy, 1)
    for uid, group in forecast.groupby("unique_id"):
        last_day = known.loc[known["unique_id"] == uid, "y"].to_numpy()[-24:]
        np.testing.assert_allclose(group["q500"], np.tile(last_day, 2))
    assert info["fallbacks"] == []


def test_weekly_naive_repeats_the_same_days_last_week(toy):
    # Window 2 is used because window 1 of the shortest toy series has only one week of history.
    forecast, info = models.forecast_simple("WeeklyNaive", toy, 2, 60, 1)
    known = data.history(toy, 2)
    for uid, group in forecast.groupby("unique_id"):
        last_week = known.loc[known["unique_id"] == uid, "y"].to_numpy()[-168:]
        np.testing.assert_allclose(group["q500"], last_week[:48])
    assert info["fallbacks"] == []


def test_simple_models_are_scored_on_the_same_rows(toy):
    actual = data.actuals(toy, (1,))
    keys = ["unique_id", "window", "ds"]
    for name in ["SeasonalNaive", "AutoETS"]:
        forecast, _ = models.forecast_simple(name, toy, 1, 60, 1)
        merged = evaluate.attach_actuals(forecast, actual)
        pd.testing.assert_frame_equal(merged[keys], actual[keys])


def test_failures_and_timeouts_are_recorded_not_dropped(toy, monkeypatch):
    real = models._fit_predict

    def broken(name, y):
        if name == "AutoETS":
            raise RuntimeError("did not converge")
        return real(name, y)

    monkeypatch.setattr(models, "_fit_predict", broken)
    forecast, info = models.forecast_simple("AutoETS", toy, 1, 60, 1)
    assert forecast["unique_id"].nunique() == 3
    assert len(info["fallbacks"]) == 3
    assert "did not converge" in info["fallbacks"][0]["reason"]

    monkeypatch.setattr(models, "_fit_predict", real)
    _, info = models.forecast_simple("AutoARIMA", toy, 1, timeout=0.01, workers=1)
    assert all("timeout" in item["reason"] for item in info["fallbacks"])
    assert len(info["fallbacks"]) == 3


TINY = {"max_steps": 6, "val_check_steps": 2, "patience": 5}
TINY |= {"batch_size": 4, "windows_batch_size": 16}


@pytest.mark.parametrize("name", models.DEEP)
def test_deep_forecasts_do_not_depend_on_test_values(toy, name):
    params = {"learning_rate": 1e-3, "size": 16}

    def forecast(df):
        return models.forecast_deep(name, df, (0, 1, 2), 48, 1, params, TINY)[0]

    clean, dirty = forecast(toy), forecast(corrupt_from(toy, 2))
    pd.testing.assert_frame_equal(clean, dirty)
    # Values from window 1 onwards must not affect training or the window 1 forecast either.
    dirty = forecast(corrupt_from(toy, 1))
    before = clean["window"] <= 1
    pd.testing.assert_frame_equal(clean[before], dirty[before])
    assert not np.allclose(clean.loc[~before, "q500"], dirty.loc[~before, "q500"])


def test_best_weights_are_restored_after_training():
    module = torch.nn.Linear(1, 1)
    callback = models._keep_best_weights()
    for step, (loss, weight) in enumerate([(1.0, 10.0), (0.5, 20.0), (2.0, 30.0)], start=1):
        torch.nn.init.constant_(module.weight, weight)
        metrics = {"ptl/val_loss": torch.tensor(loss)}
        trainer = SimpleNamespace(sanity_checking=False, callback_metrics=metrics, global_step=step)
        callback.on_validation_end(trainer, module)
    callback.on_train_end(trainer, module)
    assert callback.best_step == 2
    assert module.weight.item() == 20.0
