
import argparse
import inspect
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from sdv.metadata import Metadata
from sdv.single_table import (
    CTGANSynthesizer,
    TVAESynthesizer
)


ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"

SEED = 42


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def create_metadata(data):
    metadata = Metadata.detect_from_dataframe(
        data=data,
        table_name="transactions"
    )

    for column in ["StockCode", "Country"]:
        metadata.update_column(
            table_name="transactions",
            column_name=column,
            sdtype="categorical"
        )

    for column in [
        "Quantity",
        "Price",
        "Month",
        "DayOfWeek",
        "Hour"
    ]:
        metadata.update_column(
            table_name="transactions",
            column_name=column,
            sdtype="numerical"
        )

    return metadata


def independent_sampling(data, num_rows, seed):
    rng = np.random.default_rng(seed)

    synthetic = {
        column: rng.choice(
            data[column].to_numpy(),
            size=num_rows,
            replace=True
        )
        for column in data.columns
    }

    return pd.DataFrame(synthetic)


def create_generator(name, metadata, epochs, batch_size):
    generator_class = (
        CTGANSynthesizer
        if name == "ctgan"
        else TVAESynthesizer
    )

    parameters = inspect.signature(
        generator_class
    ).parameters

    options = {
        "epochs": epochs,
        "batch_size": batch_size
    }

    if "enable_gpu" in parameters:
        options["enable_gpu"] = torch.cuda.is_available()
    elif "cuda" in parameters:
        options["cuda"] = torch.cuda.is_available()

    if "verbose" in parameters:
        options["verbose"] = True

    return generator_class(metadata, **options)


def synchronize_gpu():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        choices=["baseline", "ctgan", "tvae", "all"],
        default="all"
    )

    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=500)
    parser.add_argument("--rows", type=int, default=0)

    args = parser.parse_args()

    if args.batch_size % 10 != 0:
        raise ValueError(
            "Batch size must be divisible by 10."
        )

    synthetic_dir = DATA_DIR / "synthetic"

    for directory in [
        MODELS_DIR,
        RESULTS_DIR,
        synthetic_dir
    ]:
        directory.mkdir(parents=True, exist_ok=True)

    data = pd.read_csv(
        DATA_DIR / "processed" / "real_train.csv",
        dtype={"StockCode": str}
    )

    num_rows = args.rows or len(data)

    metadata = create_metadata(data)

    metadata_path = MODELS_DIR / "metadata.json"

    if metadata_path.exists():
        metadata_path.unlink()

    metadata.save_to_json(str(metadata_path))

    print(f"Training rows: {len(data):,}")
    print(f"Generation rows: {num_rows:,}")
    print(f"CUDA available: {torch.cuda.is_available()}")

    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))

    names = (
        ["baseline", "ctgan", "tvae"]
        if args.model == "all"
        else [args.model]
    )

    results = []

    for name in names:
        set_seed(SEED)

        print(f"\n--- {name.upper()} ---")

        if name == "baseline":
            training_time = 0.0

            start = time.perf_counter()

            synthetic = independent_sampling(
                data, num_rows, SEED
            )

            generation_time = time.perf_counter() - start

        else:
            model = create_generator(
                name,
                metadata,
                args.epochs,
                args.batch_size
            )

            synchronize_gpu()
            start = time.perf_counter()

            model.fit(data)

            synchronize_gpu()
            training_time = time.perf_counter() - start

            synchronize_gpu()
            start = time.perf_counter()

            synthetic = model.sample(num_rows=num_rows)

            synchronize_gpu()
            generation_time = time.perf_counter() - start

            model.save(
                filepath=str(MODELS_DIR / f"{name}.pkl")
            )

            del model

            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        synthetic.to_csv(
            synthetic_dir / f"{name}.csv",
            index=False
        )

        result = {
            "model": name,
            "training_rows": len(data),
            "synthetic_rows": len(synthetic),
            "epochs": args.epochs if name != "baseline" else 0,
            "batch_size": args.batch_size,
            "seed": SEED,
            "device": (
                "cuda"
                if name != "baseline" and torch.cuda.is_available()
                else "cpu"
            ),
            "training_seconds": round(training_time, 4),
            "generation_seconds": round(generation_time, 4)
        }

        results.append(result)

        with open(
            RESULTS_DIR / f"{name}_performance.json",
            "w",
            encoding="utf-8"
        ) as file:
            json.dump(result, file, indent=4)

        print(json.dumps(result, indent=4))

    print("\nGENERATION COMPLETED")
    print(pd.DataFrame(results))


if __name__ == "__main__":
    main()

