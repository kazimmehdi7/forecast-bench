from pathlib import Path

import pandas as pd
import pytest

from forecast_bench import data


def test_windows_are_consecutive_and_do_not_overlap(toy):
    labelled = data.add_window(toy)
    for _, series in labelled.groupby("unique_id"):
        test = series[series["window"] >= 1]
        assert len(test) == 192
        assert test["ds"].tolist() == series["ds"].tolist()[-192:]
        for window in range(5):
            assert (series["window"] == window).sum() == data.HORIZON


@pytest.mark.parametrize("window", range(5))
def test_history_ends_before_window_starts(toy, window):
    last_known = data.history(toy, window).groupby("unique_id")["ds"].max()
    target = data.actuals(toy, (window,)).groupby("unique_id")
    assert (last_known + 1 == target["ds"].min()).all()
    assert (last_known == target["cutoff"].first()).all()


def test_same_seed_gives_same_sample(toy):
    many = pd.DataFrame({"unique_id": [f"H{i}" for i in range(100)]})
    first = data.sample_ids(many, 20, seed=42)
    assert first == data.sample_ids(many.sample(frac=1, random_state=1), 20, seed=42)
    assert first != data.sample_ids(many, 20, seed=43)
    assert len(set(first)) == 20


def test_quality_report_finds_problems():
    df = pd.DataFrame(
        {
            "unique_id": ["a"] * 4 + ["b"] * 3,
            "ds": [1, 2, 2, 5, 1, 2, 3],
            "y": [1.0, 2.0, 2.0, None, 7.0, 7.0, 7.0],
        }
    )
    report = data.quality_report(df)
    assert report["missing_steps"] == 2
    assert report["duplicate_rows"] == 1
    assert report["missing_values"] == 1
    assert report["constant_series"] == 1


@pytest.mark.parametrize("name, size", [("dev", 20), ("full", 300)])
def test_saved_series_files_have_the_right_size(name, size):
    path = Path(__file__).parents[1] / "configs" / f"series_{name}.txt"
    ids = path.read_text().split()
    assert len(ids) == len(set(ids)) == size
