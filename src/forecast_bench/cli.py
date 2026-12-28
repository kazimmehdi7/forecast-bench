"""Command line entry point and the resumable experiment runner."""

import argparse
import itertools
import json
import logging
import os
import platform
import warnings
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

import pandas as pd
import yaml

from forecast_bench import data, models, report
from forecast_bench.evaluate import attach_actuals, score

PACKAGES = ["statsforecast", "neuralforecast", "utilsforecast", "torch", "pandas", "numpy"]


def hardware() -> dict:
    import torch

    cpu = platform.processor() or platform.machine()
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        names = [x for x in cpuinfo.read_text().splitlines() if x.startswith("model name")]
        cpu = names[0].split(":", 1)[1].strip() if names else cpu
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    return {"cpu": cpu, "cpu_cores": os.cpu_count(), "gpu": gpu}


def load_series(config: dict) -> pd.DataFrame:
    """Load the sampled series, checking the saved ID list against the seed."""
    df = data.load(config.get("data_path", "data/m4-hourly.parquet"))
    print("data check:", json.dumps(data.quality_report(df)))
    ids = data.sample_ids(df, config["n_series"], config["sample_seed"])
    if "series_file" in config and Path(config["series_file"]).read_text().split() != ids:
        raise ValueError(f"{config['series_file']} does not match the sample seed")
    return df[df["unique_id"].isin(ids)].reset_index(drop=True)


def job_done(out: Path, name: str) -> bool:
    return (out / "jobs" / f"{name}.json").exists()


def run_job(out: Path, name: str, meta: dict, function, *args) -> None:
    """Run one unit of work and save it. Finished jobs are skipped, so a run can resume."""
    if job_done(out, name):
        print(f"skip  {name} (already done)", flush=True)
        return
    print(f"start {name}", flush=True)
    forecast, info = function(*args)
    forecast = forecast.assign(**meta).reset_index(drop=True)
    path = out / "forecasts" / f"{name}.parquet"
    partial = path.with_suffix(".partial")
    forecast.to_parquet(partial, index=False)
    partial.replace(path)
    record = {
        "job": name,
        **meta,
        **info,
        "hardware": hardware(),
        "finished": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    # The job file is written last, so its presence means the forecasts are complete.
    partial = out / "jobs" / f"{name}.partial"
    partial.write_text(json.dumps(record, indent=2) + "\n")
    partial.replace(out / "jobs" / f"{name}.json")
    print(f"done  {name} fit={info['fit_s']:.1f}s", flush=True)


def validation_loss(out: Path, name: str, df: pd.DataFrame) -> float:
    """Mean scaled quantile loss on the validation block. Test rows are never read."""
    forecast = pd.read_parquet(out / "forecasts" / f"{name}.parquet")
    forecast = forecast[forecast["window"] == data.VAL_WINDOW]
    known = data.history(df, data.VAL_WINDOW + 1)
    actual = data.actuals(df, (data.VAL_WINDOW,))
    return float(score(attach_actuals(forecast, actual), known)["sql"].mean())


def tune(config: dict, df: pd.DataFrame, out: Path, model: str) -> dict:
    """Try the same number of settings for every model and pick one on validation data."""
    deep = config["deep"]
    grid = [
        {"learning_rate": rate, "size": size}
        for rate, size in itertools.product(deep["learning_rates"], deep["sizes"][model])
    ]
    trials = []
    for i, params in enumerate(grid):
        name = f"tune_{model}_{i}"
        context, seed = deep["tune_context"], deep["seeds"][0]
        meta = {"model": model, "context": context, "seed": seed, "stage": "tune"}
        args = (model, df, (data.VAL_WINDOW,), context, seed, params, deep["train"])
        run_job(out, name, meta, models.forecast_deep, *args)
        trials.append({"model": model, "context": context, **params})
        trials[-1]["val_sql"] = validation_loss(out, name, df)
    best = min(range(len(grid)), key=lambda i: trials[i]["val_sql"])
    for i, trial in enumerate(trials):
        trial["chosen"] = i == best
    (out / f"tuning_{model}.json").write_text(json.dumps(trials, indent=2) + "\n")
    return grid[best]


def _fixed_settings(config: dict) -> dict:
    """The settings that must not change within a run.

    The list of simple models is left out: each one has its own jobs, so adding one later cannot
    affect the results already saved.
    """
    return config | {"simple": {k: v for k, v in config["simple"].items() if k != "models"}}


def run(config: dict) -> Path:
    out = Path(config["output_dir"])
    for folder in ("forecasts", "jobs"):
        (out / folder).mkdir(parents=True, exist_ok=True)
    saved = out / "config.yaml"
    if saved.exists():
        previous = yaml.safe_load(saved.read_text())
        removed = set(previous["simple"]["models"]) - set(config["simple"]["models"])
        if removed or _fixed_settings(previous) != _fixed_settings(config):
            raise SystemExit(f"{saved} differs from this config. Use a new output_dir.")
    saved.write_text(yaml.safe_dump(config, sort_keys=False))
    info = {
        "python": platform.python_version(),
        "packages": {p: version(p) for p in PACKAGES},
        "hardware": hardware(),
        "last_started": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    (out / "run_info.json").write_text(json.dumps(info, indent=2) + "\n")

    df = load_series(config)
    # Simple models run one job per window, because they refit each time.
    simple = config["simple"]
    for model, window in itertools.product(simple["models"], data.TEST_WINDOWS):
        meta = {"model": model, "context": 0, "seed": 0, "stage": "main"}
        args = (model, df, window, simple["timeout_s"], simple["workers"])
        run_job(out, f"{model}_w{window}", meta, models.forecast_simple, *args)

    # Tune first, then train the chosen setting at every context length and seed.
    deep = config["deep"]
    windows = (data.VAL_WINDOW, *data.TEST_WINDOWS)
    for model in deep["models"]:
        params = tune(config, df, out, model)
        for context, seed in itertools.product(deep["contexts"], deep["seeds"]):
            meta = {"model": model, "context": context, "seed": seed, "stage": "main"}
            args = (model, df, windows, context, seed, params, deep["train"])
            run_job(out, f"{model}_c{context}_s{seed}", meta, models.forecast_deep, *args)

    report.build(out, df)
    return out


def main(argv: list[str] | None = None) -> None:
    warnings.filterwarnings("ignore", module="pytorch_lightning|lightning_fabric")
    for name in ("pytorch_lightning", "lightning_fabric", "lightning"):
        logging.getLogger(name).setLevel(logging.ERROR)

    parser = argparse.ArgumentParser(prog="forecast_bench", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name, text in [
        ("run", "run or resume an experiment, then build its report"),
        ("report", "rebuild tables and plots from saved forecasts, without training"),
    ]:
        commands.add_parser(name, help=text).add_argument("--config", required=True)
    args = parser.parse_args(argv)
    config = yaml.safe_load(Path(args.config).read_text())
    if args.command == "run":
        out = run(config)
    else:
        out = Path(config["output_dir"])
        report.build(out, load_series(config))
    print((out / "tables.md").read_text())
