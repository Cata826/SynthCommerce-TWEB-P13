from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd
import pytest


ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = ROOT / "experiments"
SEEDS = [42, 123, 2026]
MODELS = ["baseline", "ctgan", "tvae"]

COLUMNS = [
    "StockCode", "Quantity", "Price",
    "Country", "Month", "DayOfWeek", "Hour"
]


def experiment(seed):
    return EXPERIMENTS / f"rows_100000_top_1000_seed_{seed}"


def load_csv(path):
    assert path.is_file(), f"Missing file: {path}"
    return pd.read_csv(path, dtype={"StockCode": str})


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate_data(df):
    assert set(df.columns) == set(COLUMNS)
    assert not df.isna().any().any()
    assert (df["Quantity"] > 0).all()
    assert (df["Price"] > 0).all()
    assert df["Month"].between(1, 12).all()
    assert df["DayOfWeek"].between(0, 6).all()
    assert df["Hour"].between(0, 23).all()
    assert np.isfinite(df[["Quantity", "Price"]]).all().all()


@pytest.mark.parametrize(
    "filename,expected_rows",
    [
        ("real_train.csv", 80128),
        ("real_test.csv", 19863),
        ("real_holdout.csv", 193903),
    ]
)
def test_real_datasets(filename, expected_rows):
    df = load_csv(experiment(42) / "processed" / filename)
    assert len(df) == expected_rows
    validate_data(df)


@pytest.mark.parametrize("seed", [123, 2026])
def test_identical_real_data_across_seeds(seed):
    for filename in [
        "real_train.csv",
        "real_test.csv",
        "real_holdout.csv",
        "train_invoices.csv",
        "test_invoices.csv",
        "holdout_invoices.csv",
        "excluded_development_invoices.csv",
        "top_products.csv",
    ]:
        original = experiment(42) / "processed" / filename
        candidate = experiment(seed) / "processed" / filename

        assert sha256(original) == sha256(candidate)


def test_invoice_split_independence():
    processed = experiment(42) / "processed"

    files = [
        "train_invoices.csv",
        "test_invoices.csv",
        "holdout_invoices.csv",
        "excluded_development_invoices.csv",
    ]

    groups = []

    for filename in files:
        df = pd.read_csv(processed / filename, dtype=str)
        assert not df.empty
        groups.append(set(df.iloc[:, 0]))

    for i in range(len(groups)):
        for j in range(i + 1, len(groups)):
            assert groups[i].isdisjoint(groups[j]), (
                f"Invoice overlap: {files[i]} and {files[j]}"
            )


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("model", MODELS)
def test_synthetic_dataset(seed, model):
    folder = experiment(seed)

    df = load_csv(folder / "synthetic" / f"{model}.csv")
    real = load_csv(folder / "processed" / "real_train.csv")

    assert len(df) == 80128
    validate_data(df)

    assert set(df.StockCode).issubset(set(real.StockCode))
    assert set(df.Country).issubset(set(real.Country))


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("model", MODELS)
def test_experiment_metadata(seed, model):
    folder = experiment(seed)

    path = folder / "results" / f"{model}_performance.json"
    metadata = json.loads(path.read_text(encoding="utf-8-sig"))

    assert metadata["model"] == model
    assert metadata["seed"] == seed
    assert metadata["training_rows"] == 80128
    assert metadata["synthetic_rows"] == 80128
    assert metadata["batch_size"] == 500
    assert metadata["epochs"] == (0 if model == "baseline" else 300)
    assert metadata["training_seconds"] >= 0
    assert metadata["generation_seconds"] >= 0


@pytest.mark.parametrize("seed", SEEDS)
def test_saved_models(seed):
    for model in ["ctgan", "tvae"]:
        path = experiment(seed) / "models" / f"{model}.pkl"

        assert path.is_file()
        assert path.stat().st_size > 0


@pytest.mark.parametrize("seed", SEEDS)
def test_classification_metrics(seed):
    for folder in [
        experiment(seed) / "results_v2",
        ROOT / "results_holdout" / f"seed_{seed}",
    ]:
        df = load_csv(folder / "classification.csv")

        assert set(df.model) == {
            "dummy", "real", "baseline", "ctgan", "tvae"
        }
        assert len(df) == 5

        for metric in [
            "accuracy", "balanced_accuracy", "precision",
            "recall", "f1", "auc", "average_precision",
        ]:
            assert df[metric].between(0, 1).all()


@pytest.mark.parametrize("seed", SEEDS)
def test_regression_metrics(seed):
    for folder in [
        experiment(seed) / "results_v2",
        ROOT / "results_holdout" / f"seed_{seed}",
    ]:
        df = load_csv(folder / "regression.csv")

        assert len(df) == 5
        assert (df["mae"] >= 0).all()
        assert (df["rmse"] >= 0).all()
        assert (df["r2"] <= 1).all()

        assert np.isfinite(
            df[["mae", "rmse", "r2"]]
        ).all().all()


@pytest.mark.parametrize("seed", SEEDS)
def test_privacy_metrics(seed):
    for folder in [
        experiment(seed) / "results_v2",
        ROOT / "results_holdout" / f"seed_{seed}",
    ]:
        df = load_csv(folder / "privacy.csv")

        assert len(df) == 8
        assert set(df.scale) == {"minmax", "q05_q95"}

        assert df.exact_match_pct.between(0, 100).all()
        assert df.zero_dcr_pct.between(0, 100).all()
        assert df.median_nndr.between(0, 1).all()

        assert (df.median_dcr >= 0).all()
        assert (df.p05_dcr >= 0).all()
        assert (df.p05_dcr <= df.median_dcr).all()

        assert (df.query_rows == 2000).all()
        assert (df.reference_rows == 5000).all()


@pytest.mark.parametrize("seed", SEEDS)
def test_holdout_configuration(seed):
    path = (
        ROOT / "results_holdout" /
        f"seed_{seed}" / "config.json"
    )

    config = json.loads(path.read_text(encoding="utf-8-sig"))

    assert config["seed"] == seed
    assert config["evaluation_seed"] == 42
    assert config["train_rows"] == 80128
    assert config["holdout_rows"] == 193903
    assert config["epochs"] == 300
    assert config["batch_size"] == 500
    assert config["test_role"] == "final holdout"
    assert np.isclose(config["threshold"], 17.7)

    for filename, expected in config["processed_hashes"].items():
        path = experiment(seed) / "processed" / filename
        assert sha256(path) == expected


@pytest.mark.parametrize(
    "directory,table",
    [
        ("results_final", "classification"),
        ("results_final", "regression"),
        ("results_final", "privacy"),
        ("results_final", "diagnostics"),
        ("results_final", "fidelity"),
        ("results_final", "performance"),
        ("results_holdout", "classification"),
        ("results_holdout", "regression"),
        ("results_holdout", "privacy"),
    ]
)
def test_aggregated_results(directory, table):
    folder = ROOT / directory

    raw = load_csv(folder / f"{table}_all_seeds.csv")
    summary = load_csv(folder / f"{table}_summary.csv")

    assert set(raw.seed) == set(SEEDS)

    groups = ["model"]

    if "scale" in raw.columns:
        groups.append("scale")

    assert (raw.groupby(groups).size() == 3).all()

    numeric = [
        c for c in raw.select_dtypes(include="number").columns
        if c != "seed"
    ]

    expected = raw.groupby(groups)[numeric].agg(["mean", "std"])
    expected = expected.reset_index()

    expected.columns = [
        "_".join(str(x) for x in col if x)
        if isinstance(col, tuple) else col
        for col in expected.columns
    ]

    expected = expected.sort_values(groups).reset_index(drop=True)
    summary = summary.sort_values(groups).reset_index(drop=True)

    pd.testing.assert_frame_equal(
        expected[summary.columns],
        summary,
        check_dtype=False,
        check_exact=False,
        rtol=1e-8,
        atol=1e-10,
    )

