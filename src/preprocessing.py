
import argparse
import json
from pathlib import Path

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit


ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
OUTPUT_DIR = ROOT / "data" / "processed"

RANDOM_STATE = 42


def load_dataset():
    files = list(RAW_DIR.glob("*.xlsx"))

    if len(files) != 1:
        raise ValueError(
            "Expected exactly one Excel file in data/raw."
        )

    print(f"Loading: {files[0].name}")

    sheets = pd.read_excel(
        files[0],
        sheet_name=None,
        engine="openpyxl"
    )

    for name, sheet in sheets.items():
        print(f"Sheet: {name}, rows: {len(sheet):,}")

    df = pd.concat(
        sheets.values(),
        ignore_index=True
    )

    df.columns = df.columns.str.strip()

    df = df.rename(columns={
        "InvoiceNo": "Invoice",
        "UnitPrice": "Price",
        "CustomerID": "Customer ID"
    })

    return df


def preprocess(df, max_rows=20000):
    report = {
        "original_rows": len(df),
        "original_columns": df.columns.tolist(),
        "missing_values": df.isna().sum().to_dict()
    }

    columns = [
        "Invoice",
        "StockCode",
        "Quantity",
        "Price",
        "InvoiceDate",
        "Country"
    ]

    df = df[columns].copy()

    # Convert data types
    df["Quantity"] = pd.to_numeric(
        df["Quantity"], errors="coerce"
    )

    df["Price"] = pd.to_numeric(
        df["Price"], errors="coerce"
    )

    df["InvoiceDate"] = pd.to_datetime(
        df["InvoiceDate"], errors="coerce"
    )

    # Remove incomplete records
    before = len(df)
    df = df.dropna(subset=columns).copy()
    report["missing_rows_removed"] = before - len(df)

    df["Invoice"] = df["Invoice"].astype(str)
    df["StockCode"] = df["StockCode"].astype(str)
    df["Country"] = df["Country"].astype(str)

    # Remove cancelled invoices
    before = len(df)

    df = df[
        ~df["Invoice"].str.upper().str.startswith("C")
    ].copy()

    report["cancelled_rows_removed"] = before - len(df)

    # Keep completed, positive-value purchases
    before = len(df)

    df = df[
        (df["Quantity"] > 0) &
        (df["Price"] > 0)
    ].copy()

    report["nonpositive_rows_removed"] = before - len(df)

    # Keep ordinary product codes
    before = len(df)

    df = df[
        df["StockCode"].str.match(
            r"^\d{5}[A-Za-z]*$"
        )
    ].copy()

    report["nonproduct_rows_removed"] = before - len(df)

    # Remove duplicate transaction rows
    before = len(df)
    df = df.drop_duplicates().copy()
    report["duplicates_removed"] = before - len(df)

    # Extract temporal features
    df["Month"] = df["InvoiceDate"].dt.month
    df["DayOfWeek"] = df["InvoiceDate"].dt.dayofweek
    df["Hour"] = df["InvoiceDate"].dt.hour

    report["cleaned_rows"] = len(df)

    # Select a development subset by invoice
    if max_rows > 0 and len(df) > max_rows:
        invoice_sizes = (
            df.groupby("Invoice")
            .size()
            .sample(frac=1, random_state=RANDOM_STATE)
        )

        selected = invoice_sizes[
            invoice_sizes.cumsum() <= max_rows
        ].index

        df = df[
            df["Invoice"].isin(selected)
        ].copy()

    report["selected_rows"] = len(df)

    # Split by invoice to avoid invoice-level leakage
    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.2,
        random_state=RANDOM_STATE
    )

    train_idx, test_idx = next(
        splitter.split(df, groups=df["Invoice"])
    )

    train = df.iloc[train_idx].copy()
    test = df.iloc[test_idx].copy()

    assert not (
        set(train["Invoice"]) &
        set(test["Invoice"])
    )

    # Group rare product categories using training data only
    top_products = (
        train["StockCode"]
        .value_counts()
        .head(200)
        .index
    )

    for dataset in [train, test]:
        dataset["StockCode"] = dataset["StockCode"].where(
            dataset["StockCode"].isin(top_products),
            "OTHER"
        )

    final_columns = [
        "StockCode",
        "Quantity",
        "Price",
        "Country",
        "Month",
        "DayOfWeek",
        "Hour"
    ]

    train = train[final_columns].reset_index(drop=True)
    test = test[final_columns].reset_index(drop=True)

    report["training_rows"] = len(train)
    report["testing_rows"] = len(test)
    report["final_columns"] = final_columns
    report["random_state"] = RANDOM_STATE

    report["training_fraction"] = (
        len(train) / (len(train) + len(test))
    )

    return train, test, report


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--max-rows",
        type=int,
        default=20000,
        help="Approximate maximum rows. 0 uses all data."
    )

    args = parser.parse_args()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df = load_dataset()

    train, test, report = preprocess(
        df,
        max_rows=args.max_rows
    )

    train.to_csv(
        OUTPUT_DIR / "real_train.csv",
        index=False
    )

    test.to_csv(
        OUTPUT_DIR / "real_test.csv",
        index=False
    )

    with open(
        OUTPUT_DIR / "preprocessing_report.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            report,
            file,
            indent=4,
            default=str
        )

    print("\nPREPROCESSING COMPLETED")
    print(json.dumps(report, indent=4, default=str))

    print("\nTraining data:")
    print(train.head())

    print("\nTesting data:")
    print(test.head())


if __name__ == "__main__":
    main()

