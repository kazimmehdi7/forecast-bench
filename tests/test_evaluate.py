import numpy as np
import pandas as pd
import pytest

from forecast_bench import evaluate


@pytest.fixture
def small_example():
    """Training values rise by 1 per step, so the seasonal (lag 24) scale is exactly 24."""
    full = pd.DataFrame({"unique_id": "a", "ds": range(1, 33), "y": np.arange(1.0, 33.0)})
    full.loc[full["ds"] > 30, "y"] = [100.0, 200.0]
    scored = pd.DataFrame(
        {
            "unique_id": "a",
            "window": 1,
            "cutoff": 30,
            "ds": [31, 32],
            "y": [100.0, 200.0],
            "q025": [80.0, 210.0],
            "q100": [90.0, 220.0],
            "q500": [112.0, 236.0],
            "q900": [120.0, 240.0],
            "q975": [130.0, 250.0],
        }
    )
    return scored, full


def test_metrics_match_hand_calculation(small_example):
    row = evaluate.score(*small_example).iloc[0]
    # Absolute errors 12 and 36, mean 24, scale 24.
    assert row["mase"] == pytest.approx(1.0)
    # Pinball loss is q * (y - f) when y >= f and (1 - q) * (f - y) otherwise.
    step_1 = 0.025 * 20 + 0.1 * 10 + 0.5 * 12 + 0.1 * 20 + 0.025 * 30
    step_2 = 0.975 * 10 + 0.9 * 20 + 0.5 * 36 + 0.1 * 40 + 0.025 * 50
    assert row["sql"] == pytest.approx((step_1 + step_2) / 10 / 24)
    # Step 1 is inside both intervals and step 2 is outside both.
    assert row["cov80"] == row["cov95"] == 0.5


def test_scale_ignores_everything_after_the_cutoff(small_example):
    scored, full = small_example
    changed = full.copy()
    changed.loc[changed["ds"] > 30, "y"] = 1e6
    pd.testing.assert_frame_equal(evaluate.score(scored, full), evaluate.score(scored, changed))


def test_scale_is_separate_for_each_window():
    steps = np.arange(1, 101)
    # The lag-24 difference is 24 up to step 50 and larger afterwards.
    y = np.where(steps <= 50, steps, steps * 3.0)
    full = pd.DataFrame({"unique_id": "a", "ds": steps, "y": y})
    rows = []
    for window, cutoff in [(1, 50), (2, 99)]:
        value = y[cutoff]
        rows.append({"unique_id": "a", "window": window, "cutoff": cutoff, "ds": cutoff + 1})
        rows[-1] |= {"y": value, **dict.fromkeys(evaluate.QUANTILES, value + 24)}
    out = evaluate.score(pd.DataFrame(rows), full)
    late_scale = np.abs(y[24:99] - y[:75]).mean()
    assert out["mase"].tolist() == pytest.approx([1.0, 24 / late_scale])


def test_different_rows_are_rejected(small_example):
    scored, _ = small_example
    actual = scored[["unique_id", "window", "cutoff", "ds", "y"]]
    forecast = scored.drop(columns=["y", "cutoff"])
    assert len(evaluate.attach_actuals(forecast, actual)) == 2
    with pytest.raises(ValueError, match="same rows"):
        evaluate.attach_actuals(forecast.iloc[:1], actual)
    with pytest.raises(ValueError, match="duplicate"):
        evaluate.attach_actuals(pd.concat([forecast, forecast]), actual)


def test_bootstrap_interval_contains_mean_and_is_repeatable():
    values = np.random.default_rng(1).normal(1, 0.2, 50)
    lo, hi = evaluate.bootstrap_ci(values)
    assert lo < values.mean() < hi
    assert (lo, hi) == evaluate.bootstrap_ci(values)


def test_crossing_rate():
    ordered = dict(zip(evaluate.QUANTILES, [1, 2, 3, 4, 5], strict=True))
    crossed = dict(zip(evaluate.QUANTILES, [1, 3, 2, 4, 5], strict=True))
    assert evaluate.crossing_rate(pd.DataFrame([ordered, crossed])) == 0.5
