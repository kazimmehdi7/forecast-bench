import json

import pandas as pd
import pytest

from forecast_bench import cli, models, report


@pytest.fixture
def config(toy, tmp_path):
    toy.to_parquet(tmp_path / "toy.parquet", index=False)
    train = {"max_steps": 4, "val_check_steps": 2, "patience": 2}
    train |= {"batch_size": 4, "windows_batch_size": 16}
    return {
        "output_dir": str(tmp_path / "out"),
        "data_path": str(tmp_path / "toy.parquet"),
        "n_series": 2,
        "sample_seed": 0,
        "simple": {"models": ["SeasonalNaive", "AutoETS"], "workers": 1, "timeout_s": 60},
        "deep": {
            "models": ["NHITS"],
            "seeds": [1, 2],
            "contexts": [24, 48],
            "tune_context": 24,
            "learning_rates": [0.001],
            "sizes": {"NHITS": [8, 16]},
            "train": train,
        },
    }


@pytest.mark.slow
def test_end_to_end_resume_and_rebuild(config, monkeypatch):
    out = cli.run(config)
    summary = pd.read_csv(out / "metrics" / "summary.csv")
    assert summary["model"].tolist() == ["SeasonalNaive", "AutoETS", "NHITS"]
    assert summary[["mase", "sql", "cov80", "cov95"]].notna().all(axis=None)
    for name in ("config.yaml", "run_info.json", "tables.md", "plots/accuracy.png"):
        assert (out / name).exists()

    # Every model has one test forecast per series, window and step.
    metrics = pd.read_csv(out / "metrics" / "per_series_window.csv")
    test = metrics[metrics["window"] > 0]
    assert (test.groupby(["model", "context", "seed"]).size() == 2 * 4).all()

    # An interrupted run repeats only the missing job.
    (out / "jobs" / "SeasonalNaive_w1.json").unlink()
    calls = []
    real = models.forecast_simple
    monkeypatch.setattr(models, "forecast_simple", lambda *a: calls.append(a[:1]) or real(*a))
    monkeypatch.setattr(models, "forecast_deep", None)
    cli.run(config)
    assert calls == [("SeasonalNaive",)]

    # Accuracy can be rebuilt from the saved forecasts alone.
    after = pd.read_csv(out / "metrics" / "summary.csv")
    pd.testing.assert_series_equal(after["mase"], summary["mase"])

    with pytest.raises(SystemExit, match="differs"):
        cli.run(config | {"sample_seed": 1})
    without_ets = config["simple"] | {"models": ["SeasonalNaive"]}
    with pytest.raises(SystemExit, match="differs"):
        cli.run(config | {"simple": without_ets})

    # A simple model can be added to a finished run without repeating anything else.
    calls.clear()
    with_weekly = config["simple"] | {"models": ["SeasonalNaive", "WeeklyNaive", "AutoETS"]}
    cli.run(config | {"simple": with_weekly})
    assert calls == [("WeeklyNaive",)] * 4


@pytest.mark.slow
def test_tuning_never_stores_test_forecasts(config, toy, tmp_path):
    out = tmp_path / "tune"
    for folder in ("forecasts", "jobs"):
        (out / folder).mkdir(parents=True)
    cli.tune(config, toy, out, "NHITS")
    for path in out.glob("forecasts/*.parquet"):
        assert pd.read_parquet(path)["window"].unique().tolist() == [0]
    trials = json.loads((out / "tuning_NHITS.json").read_text())
    assert sum(t["chosen"] for t in trials) == 1


def test_context_choice_uses_validation_only():
    rows = [
        {"model": "NHITS", "context": 48, "window": 0, "sql": 1.0},
        {"model": "NHITS", "context": 168, "window": 0, "sql": 2.0},
        # The test windows would favour the other length.
        {"model": "NHITS", "context": 48, "window": 1, "sql": 9.0},
        {"model": "NHITS", "context": 168, "window": 1, "sql": 0.1},
    ]
    assert report.choose_contexts(pd.DataFrame(rows)) == {"NHITS": 48}
