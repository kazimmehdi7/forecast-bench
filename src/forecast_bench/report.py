"""Rebuild every table and plot from saved forecasts. No training happens here."""

import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

from forecast_bench import data
from forecast_bench.evaluate import (
    HORIZON_BUCKETS,
    METRICS,
    attach_actuals,
    bootstrap_ci,
    crossing_rate,
    score,
    score_by_horizon,
)
from forecast_bench.models import DEEP, SIMPLE

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

BASELINE = "SeasonalNaive"
RUN = ["model", "context", "seed"]
INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"
GROUP_COLORS = {"Simple": "#257de0", "Deep": "#f47230"}
DEEP_COLORS = dict(zip(DEEP, ["#257de0", "#f47230", "#00b894"], strict=True))


def _markdown(table: pd.DataFrame, digits: int = 3) -> str:
    def cell(value) -> str:
        if isinstance(value, float | np.floating):
            if np.isnan(value):
                return "-"
            # Small settings such as a learning rate of 0.0003 must not print as 0.000.
            return f"{value:g}" if 0 < abs(value) < 10**-digits else f"{value:.{digits}f}"
        return str(value)

    rows = [list(table.columns), ["---"] * table.shape[1]]
    rows += [[cell(v) for v in row] for row in table.itertuples(index=False)]
    return "\n".join("| " + " | ".join(row) + " |" for row in rows)


def _load(out: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    jobs = pd.DataFrame([json.loads(p.read_text()) for p in sorted((out / "jobs").glob("*.json"))])
    main = jobs[jobs["stage"] == "main"]
    frames = [pd.read_parquet(out / "forecasts" / f"{job}.parquet") for job in main["job"]]
    return jobs, pd.concat(frames, ignore_index=True)


def choose_contexts(metrics: pd.DataFrame) -> dict[str, int]:
    """Context length per deep model with the lowest validation loss, averaged over seeds."""
    validation = metrics[metrics["window"] == data.VAL_WINDOW]
    losses = validation.groupby(["model", "context"])["sql"].mean()
    return {model: int(group.idxmin()[1]) for model, group in losses.groupby(level="model")}


def _score_runs(forecasts: pd.DataFrame, df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    metrics, horizons = [], []
    for run, group in forecasts.groupby(RUN):
        windows = data.TEST_WINDOWS
        if run[0] in DEEP:
            windows = (data.VAL_WINDOW, *windows)
        # Raises unless this run covers exactly the expected series, windows and steps.
        scored = attach_actuals(group.drop(columns=RUN + ["stage"]), data.actuals(df, windows))
        labels = dict(zip(RUN, run, strict=True))
        metrics.append(score(scored, df).assign(**labels))
        test = scored[scored["window"] != data.VAL_WINDOW]
        horizons.append(score_by_horizon(test, df).assign(**labels))
    return pd.concat(metrics, ignore_index=True), pd.concat(horizons, ignore_index=True)


def _summary(test: pd.DataFrame, forecasts: pd.DataFrame, jobs: pd.DataFrame) -> pd.DataFrame:
    """One row per model, using only its chosen context length."""
    per_series = test.groupby(["model", "unique_id"])[METRICS].mean()
    baseline = per_series.loc[BASELINE, "mase"]
    rows = []
    for model in [m for m in SIMPLE + DEEP if m in per_series.index.get_level_values(0)]:
        mine = per_series.loc[model]
        by_seed = test[test["model"] == model].groupby("seed")[METRICS].mean()
        context = int(test.loc[test["model"] == model, "context"].iloc[0])
        chosen = (jobs["model"] == model) & (jobs["context"] == context)
        main = jobs[chosen & (jobs["stage"] == "main")]
        tuning = jobs[(jobs["model"] == model) & (jobs["stage"] == "tune")]
        picked = forecasts[(forecasts["model"] == model) & (forecasts["context"] == context)]
        picked = picked[picked["window"] != data.VAL_WINDOW]
        n_seeds = main["seed"].nunique()
        row = {"model": model, "context": context or "all"}
        for metric in ("mase", "sql"):
            lo, hi = bootstrap_ci(mine[metric].to_numpy())
            row |= {metric: mine[metric].mean(), f"{metric}_lo": lo, f"{metric}_hi": hi}
            row[f"{metric}_seed_sd"] = by_seed[metric].std() if n_seeds > 1 else np.nan
        row |= {
            "mase_median": mine["mase"].median(),
            "cov80": mine["cov80"].mean(),
            "cov95": mine["cov95"].mean(),
            "beats_naive": np.nan
            if model == BASELINE
            else float((mine["mase"] < baseline.loc[mine.index]).mean()),
            # Simple models: total of the four refits. Deep models: one training run.
            "fit_s": main["fit_s"].sum() / n_seeds,
            "predict_s": main["predict_s"].sum() / n_seeds,
            "tuning_s": tuning["fit_s"].sum() if len(tuning) else 0.0,
            "crossing": crossing_rate(picked),
            "fallbacks": int(main["fallbacks"].map(len).sum()),
        }
        rows.append(row)
    return pd.DataFrame(rows)


def _by_pattern(per_series: pd.DataFrame, df: pd.DataFrame) -> pd.DataFrame:
    """MASE split by whether a series repeats weekly more strongly than daily.

    The pattern is measured only on data before the first test window.
    """

    def weekly_is_stronger(y: pd.Series) -> bool:
        return y.autocorr(7 * data.SEASON) > y.autocorr(data.SEASON)

    weekly = data.history(df, 1).groupby("unique_id")["y"].apply(weekly_is_stronger)
    label = weekly.map({True: "weekly", False: "daily"}).rename("stronger pattern")
    values = per_series.set_index("unique_id").drop(columns="best_model")
    groups = values.groupby(label)
    out = groups.mean()
    out.insert(0, "series", groups.size())
    return out.reset_index()


def _pairwise(test: pd.DataFrame) -> pd.DataFrame:
    """Paired difference of each deep model against each simple one. Below 0 favours deep."""
    wide = test.groupby(["model", "unique_id"])[["mase", "sql"]].mean()
    names = wide.index.get_level_values(0).unique()
    rows = []
    for deep in [m for m in DEEP if m in names]:
        for simple in [m for m in SIMPLE if m in names]:
            row = {"deep": deep, "simple": simple}
            for metric in ("mase", "sql"):
                gap = wide.loc[deep, metric] - wide.loc[simple, metric]
                lo, hi = bootstrap_ci(gap.to_numpy())
                row |= {f"{metric}_diff": gap.mean(), f"{metric}_lo": lo, f"{metric}_hi": hi}
            row["series_won_by_deep"] = float(
                (wide.loc[deep, "mase"] < wide.loc[simple, "mase"]).mean()
            )
            rows.append(row)
    return pd.DataFrame(rows)


def _style(ax) -> None:
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#c2c2c2")
    ax.tick_params(colors=MUTED, length=0)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _save(fig, path: Path) -> None:
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _plot_accuracy(summary: pd.DataFrame, path: Path, n_series: int) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
    rows = np.arange(len(summary))[::-1]
    titles = {"mase": "Point accuracy (MASE)", "sql": "Whole range (scaled quantile loss)"}
    for ax, (metric, title) in zip(axes, titles.items(), strict=True):
        for y, item in zip(rows, summary.to_dict("records"), strict=True):
            color = GROUP_COLORS["Deep" if item["model"] in DEEP else "Simple"]
            ax.plot([item[f"{metric}_lo"], item[f"{metric}_hi"]], [y, y], color=color, lw=2)
            ax.plot(item[metric], y, "o", color=color, ms=7)
            ax.annotate(
                f"{item[metric]:.2f}",
                (item[metric], y),
                xytext=(0, 7),
                textcoords="offset points",
                ha="center",
                color=INK,
                fontsize=9,
            )
        ax.set_title(title, loc="left", color=INK, fontsize=11)
        ax.set_yticks(rows, summary["model"], color=INK)
        ax.set_ylim(-0.5, len(summary) - 0.3)
        ax.set_xlim(left=0)
        ax.set_xlabel("lower is better", color=MUTED)
        _style(ax)
    handles = [
        plt.Line2D([], [], color=c, marker="o", lw=2, label=f"{g} models")
        for g, c in GROUP_COLORS.items()
    ]
    fig.legend(
        handles=handles, loc="upper right", ncols=2, frameon=False, bbox_to_anchor=(0.98, 1.06)
    )
    note = f"Mean over {n_series} series and 4 test windows. Bars: 95% bootstrap over series."
    fig.text(0.01, -0.04, note, color=MUTED, fontsize=9)
    fig.tight_layout()
    _save(fig, path)


def _plot_cost(summary: pd.DataFrame, path: Path, hardware: str) -> None:
    fig, ax = plt.subplots(figsize=(7, 4))
    ordered = summary.assign(cost=summary["fit_s"] + summary["predict_s"]).sort_values("cost")
    for i, item in enumerate(ordered.to_dict("records")):
        color = GROUP_COLORS["Deep" if item["model"] in DEEP else "Simple"]
        cost = item["fit_s"] + item["predict_s"]
        ax.plot(cost, item["sql"], "o", color=color, ms=10, mec="white", mew=1.5)
        ax.annotate(
            item["model"],
            (cost, item["sql"]),
            # Alternate above and below, so models with a similar cost do not overlap.
            xytext=(0, 9 if i % 2 else -18),
            textcoords="offset points",
            ha="center",
            color=INK,
            fontsize=10,
        )
    ax.set_xscale("log")
    ax.margins(x=0.14, y=0.18)
    ax.set_ylim(bottom=0)
    ax.set_title("Accuracy against compute", loc="left", color=INK, fontsize=11)
    ax.set_xlabel("fit + forecast time for all 4 windows, seconds (log scale)", color=MUTED)
    ax.set_ylabel("scaled quantile loss (lower is better)", color=MUTED)
    _style(ax)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    handles = [
        plt.Line2D([], [], color=c, marker="o", lw=0, ms=8, label=f"{g} models")
        for g, c in GROUP_COLORS.items()
    ]
    ax.legend(handles=handles, frameon=False, loc="upper left")
    fig.text(0.01, -0.03, f"{hardware}. Tuning time is not included.", color=MUTED, fontsize=9)
    fig.tight_layout()
    _save(fig, path)


def _plot_contexts(contexts: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 3.8))
    lengths = sorted(contexts["context"].unique())
    for model, group in contexts.groupby("model"):
        group = group.sort_values("context")
        x = [lengths.index(c) for c in group["context"]]
        color = DEEP_COLORS[model]
        ax.plot(x, group["test_sql"], color=color, lw=2, marker="o", ms=8, mec="white", label=model)
        chosen = group["chosen"].to_numpy()
        ax.plot(
            np.array(x)[chosen], group["test_sql"][chosen], "o", ms=15, mfc="none", mec=color, mew=2
        )
    ax.set_xticks(range(len(lengths)), lengths)
    ax.set_ylim(bottom=0)
    ax.set_title("Effect of context length", loc="left", color=INK, fontsize=11)
    ax.set_xlabel("context length, hours", color=MUTED)
    ax.set_ylabel("test scaled quantile loss", color=MUTED)
    _style(ax)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.legend(frameon=False, ncols=3, loc="lower left")
    note = "Rings mark the length chosen on validation data. Lower is better."
    fig.text(0.01, -0.03, note, color=MUTED, fontsize=9)
    fig.tight_layout()
    _save(fig, path)


def build(out: Path, df: pd.DataFrame) -> None:
    jobs, forecasts = _load(out)
    metrics, horizons = _score_runs(forecasts, df)
    # The context length is fixed here, before any test score is looked at.
    contexts = choose_contexts(metrics)

    def is_main(table: pd.DataFrame) -> pd.Series:
        return table["context"] == table["model"].map(contexts).fillna(0)

    test_all = metrics[metrics["window"] != data.VAL_WINDOW]
    test = test_all[is_main(test_all)]
    horizons = horizons[is_main(horizons)]
    summary = _summary(test, forecasts, jobs)
    order = summary["model"].tolist()

    tables = {"summary": summary}
    columns = [f"window {w}" for w in data.TEST_WINDOWS]
    by_window = test.pivot_table(index="model", columns="window", values="mase").loc[order]
    tables["by_window"] = by_window.set_axis(columns, axis=1).reset_index()
    by_horizon = horizons.pivot_table(index="model", columns="steps", values=["mase", "sql"])
    by_horizon = by_horizon.loc[order]
    by_horizon = by_horizon[[(m, b) for m in ("mase", "sql") for b in HORIZON_BUCKETS]]
    by_horizon.columns = [f"{m} {b}" for m, b in by_horizon.columns]
    tables["by_horizon"] = by_horizon.reset_index()
    per_series = test.pivot_table(index="unique_id", columns="model", values="mase")[order]
    per_series.insert(0, "best_model", per_series.idxmin(axis=1))
    per_series = per_series.reset_index()
    tables["per_series"] = per_series
    tables["by_pattern"] = _by_pattern(per_series, df)
    wins = per_series["best_model"].value_counts().reindex(order, fill_value=0)

    if contexts:
        tables["pairwise"] = _pairwise(test)
        deep = metrics[metrics["model"].isin(DEEP)]
        keys = ["model", "context"]
        is_val = deep["window"] == data.VAL_WINDOW
        table = pd.DataFrame(
            {
                "val_sql": deep[is_val].groupby(keys)["sql"].mean(),
                "test_sql": deep[~is_val].groupby(keys)["sql"].mean(),
                "test_mase": deep[~is_val].groupby(keys)["mase"].mean(),
            }
        ).reset_index()
        table["chosen"] = table["context"] == table["model"].map(contexts)
        tables["contexts"] = table
        trials = [json.loads(p.read_text()) for p in sorted(out.glob("tuning_*.json"))]
        tables["tuning"] = pd.DataFrame([row for model in trials for row in model])
    failures = [f"{j['model']} {f}" for j in jobs.to_dict("records") for f in j["fallbacks"]]

    (out / "metrics").mkdir(exist_ok=True)
    (out / "plots").mkdir(exist_ok=True)
    metrics.to_csv(out / "metrics" / "per_series_window.csv", index=False, float_format="%.6g")
    for name, table in tables.items():
        table.to_csv(out / "metrics" / f"{name}.csv", index=False, float_format="%.6g")

    names = sorted(
        {f"{h['gpu'] or 'no GPU'}, {h['cpu_cores']} x {h['cpu']}" for h in jobs["hardware"]}
    )
    hardware = "; ".join(names)
    n_series = df["unique_id"].nunique()
    _plot_accuracy(summary, out / "plots" / "accuracy.png", n_series)
    _plot_cost(summary, out / "plots" / "cost.png", hardware)
    if contexts and tables["contexts"]["context"].nunique() > 1:
        _plot_contexts(tables["contexts"], out / "plots" / "contexts.png")

    n_seeds = int(jobs.loc[jobs["model"].isin(DEEP), "seed"].nunique())
    titles = {
        "summary": "Summary",
        "pairwise": "Deep minus simple, paired by series (below 0 favours the deep model)",
        "by_window": "MASE by test window",
        "by_horizon": "Results by forecast step",
        "by_pattern": "MASE by stronger pattern in the training data",
        "contexts": "Context length",
        "tuning": "Tuning trials (first seed only, chosen on validation loss)",
    }
    lines = [
        f"# Results: {n_series} series, {n_seeds} deep model seed(s)",
        f"Hardware: {hardware}",
        "Series won by each model (lowest MASE): "
        + ", ".join(f"{model} {count}" for model, count in wins.items()),
        f"Fallbacks and timeouts: {len(failures)}",
        *[f"- {failure}" for failure in failures],
    ]
    for name, title in titles.items():
        if name in tables:
            lines += [f"## {title}", _markdown(tables[name])]
    (out / "tables.md").write_text("\n\n".join(lines) + "\n")
