"""Reproduce the full King County grid, timing repeats, and report figures."""

import csv
import hashlib
import json
from pathlib import Path
import platform
import sys
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np

from ensembles.boosting import GradientBoostingMSE
from ensembles.random_forest import RandomForestMSE
from ensembles.utils import rmsle

SEED = 317
SEEDS = (317, 318, 319)
COUNTS = (10, 25, 50, 100, 200)
FACTORS = {
    "features": ("max_features", (0.25, 0.5, 1.0)),
    "depth": ("max_depth", (3, 6, 12, None)),
    "rate": ("learning_rate", (0.03, 0.05, 0.1, 0.2, 0.4)),
}
TITLES = {
    "count": "Число деревьев",
    "features": "Доля признаков при разбиении",
    "depth": "Максимальная глубина",
    "rate": "Темп обучения",
}


def load_data(path):
    """Split by property ID, then discard the ID and the raw date string."""
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        features = [name for name in reader.fieldnames if name not in ("id", "date", "price")]
        rows = list(reader)
    ids = np.array([row["id"] for row in rows])
    groups = np.random.default_rng(SEED).permutation(np.unique(ids))
    val = np.isin(ids, groups[: len(groups) // 5])
    x = np.array([[float(row[name]) for name in features] for row in rows])
    y = np.array([float(row["price"]) for row in rows])
    if not np.isfinite(x).all() or not np.isfinite(y).all() or (y < 0).any():
        raise ValueError("Expected finite features and nonnegative prices")
    return x[~val], y[~val], x[val], y[val]


def make_model(kind, parameters, seed):
    """Construct an ensemble using a reproducible tree and bootstrap seed."""
    tree = {key: parameters[key] for key in ("max_depth", "max_features")}
    tree["random_state"] = seed
    if kind == "rf":
        return RandomForestMSE(parameters["count"], tree)
    return GradientBoostingMSE(parameters["count"], tree, parameters["learning_rate"])


def measure(kind, parameters, data):
    """Measure independent fits, including every raw observation."""
    x, y, x_val, y_val = data
    observations = []
    for seed in SEEDS:
        model = make_model(kind, parameters, seed)
        started = perf_counter()
        model.fit(x, y)
        elapsed = perf_counter() - started
        observations.append({
            "seed": seed,
            "train_rmsle": rmsle(y, model.predict(x)),
            "val_rmsle": rmsle(y_val, model.predict(x_val)),
            "fit_seconds": elapsed,
        })
    return observations


def summarize(observations):
    """Report arithmetic mean and sample standard deviation over three runs."""
    result = {}
    for key in ("train_rmsle", "val_rmsle", "fit_seconds"):
        values = [observation[key] for observation in observations]
        result[key] = float(np.mean(values))
        result[key + "_std"] = float(np.std(values, ddof=1))
    return result


def plot_results(kind, rows, out):
    """Use numeric axes and show dispersion of validation error and fit time."""
    factors = list(dict.fromkeys(row["factor"] for row in rows))
    for factor in factors:
        subset = [row for row in rows if row["factor"] == factor]
        values = [row["value"] for row in subset]
        positions = [0 if value is None else value for value in values]
        if factor == "depth":
            positions = [3, 6, 12, 16]
        fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.45), layout="constrained")
        for axis, key, label in zip(axes, ("val_rmsle", "fit_seconds"), ("RMSLE", "Время обучения, с")):
            axis.errorbar(
                positions, [row[key] for row in subset],
                yerr=[row[key + "_std"] for row in subset], fmt="o-", capsize=3, color="#215e78",
            )
            axis.set(xlabel=TITLES[factor], ylabel=label)
            axis.set_xticks(positions, ["без огр." if value is None else str(value) for value in values])
            axis.grid(alpha=0.25)
        fig.savefig(out / f"{kind}_{factor}.pdf")
        plt.close(fig)


def write_results(kind, rows, out):
    """Write all settings and all scores with mean and standard deviation."""
    fields = list(rows[0])
    with (out / f"{kind}.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def run_grid(kind, data, out, resume=False):
    """Vary one factor at a time and checkpoint each completed configuration."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    base = {"count": 100, "max_depth": 12 if kind == "rf" else 6, "max_features": 0.5, "learning_rate": 0.1}
    choices = {"count": ("count", COUNTS), **FACTORS}
    if kind == "rf":
        del choices["rate"]
    cache = out / f"{kind}_raw.json"
    fits = json.loads(cache.read_text(encoding="utf-8")) if resume and cache.exists() else {}
    rows = []
    for factor, (parameter, values) in choices.items():
        for value in values:
            settings = base | {parameter: value}
            key = json.dumps(settings, sort_keys=True)
            if key not in fits:
                fits[key] = measure(kind, settings, data)
                (out / f"{kind}_raw.json").write_text(json.dumps(fits, indent=2), encoding="utf-8")
            rows.append({"factor": factor, "value": value, **settings, **summarize(fits[key])})
            print(f"{kind} {factor}={value}: RMSLE={rows[-1]['val_rmsle']:.5f}; "
                  f"time={rows[-1]['fit_seconds']:.2f} s", flush=True)
    write_results(kind, rows, out)
    plot_results(kind, rows, out)
    return rows


def learning_curves(data, out):
    """Export per-tree training and validation scores for baseline ensembles."""
    x, y, x_val, y_val = data
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.5), layout="constrained")
    histories = {}
    for kind, axis in zip(("rf", "gb"), axes):
        model = make_model(kind, {"count": 200, "max_depth": 12 if kind == "rf" else 6,
                                  "max_features": 0.5, "learning_rate": 0.1}, SEED)
        history = model.fit(x, y, x_val, y_val)
        histories[kind] = history
        for split, label in (("train", "Обучение"), ("val", "Контроль")):
            axis.plot(np.arange(1, 201), history[split], label=label)
        axis.set(xlabel="Число деревьев", ylabel="RMSLE",
                 title="Случайный лес" if kind == "rf" else "Градиентный бустинг")
        axis.grid(alpha=0.25)
        axis.legend()
    fig.savefig(Path(out) / "learning_curves.pdf")
    plt.close(fig)
    (Path(out) / "learning_curves.json").write_text(json.dumps(histories), encoding="utf-8")


def record_environment(path, data, out):
    """Record the exact input digest, runtime, and fixed experimental protocol."""
    metadata = {
        "python": platform.python_version(), "platform": platform.platform(),
        "numpy": np.__version__, "data_sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest(),
        "train_rows": len(data[1]), "validation_rows": len(data[3]), "features": data[0].shape[1],
        "split_seed": SEED, "model_seeds": SEEDS,
        "tree_class": "sklearn.tree.DecisionTreeRegressor",
    }
    # The installed distribution version is metadata, not an additional sklearn import.
    from importlib.metadata import version  # pylint: disable=import-outside-toplevel
    metadata["scikit-learn"] = version("scikit-learn")
    (Path(out) / "environment.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")


def main():
    """Run both grids using the supplied CSV and output directory."""
    if len(sys.argv) != 3:
        raise SystemExit("Usage: python -m experiments.run PATH/TO/kc_house_data.csv OUTPUT_DIR")
    data = load_data(Path(sys.argv[1]))
    out = Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    record_environment(sys.argv[1], data, out)
    for kind in ("rf", "gb"):
        run_grid(kind, data, out, resume=True)
    learning_curves(data, out)
    from experiments.report import export_tables  # pylint: disable=import-outside-toplevel
    export_tables(out)


if __name__ == "__main__":
    main()
