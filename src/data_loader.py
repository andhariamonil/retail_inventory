"""
Module 1: Inventory Dataset Collection
=======================================
Handles loading, validation, and summarization of the retail inventory dataset.
"""

import os
import pandas as pd


class InventoryDataLoader:
    """
    Loads and validates the retail inventory CSV dataset.
    """

    REQUIRED_COLUMNS = [
        "Date", "Store ID", "Product ID", "Category", "Region",
        "Inventory Level", "Units Sold", "Units Ordered", "Demand Forecast",
        "Price", "Discount", "Weather Condition", "Holiday/Promotion",
        "Competitor Pricing", "Seasonality"
    ]

    def __init__(self, data_path: str):
        """
        Initialize the data loader.

        Args:
            data_path (str): Path to the CSV dataset file.
        """
        self.data_path = data_path

    def load_data(self) -> pd.DataFrame:
        """
        Load the CSV dataset from disk.

        Returns:
            pd.DataFrame: Loaded dataframe.
        """
        if not os.path.exists(self.data_path):
            raise FileNotFoundError(f"Dataset not found at: {self.data_path}")

        print(f"[DataLoader] Loading dataset from: {self.data_path}")
        df = pd.read_csv(self.data_path)
        print(f"[DataLoader] Dataset loaded successfully.")
        print(f"  Shape   : {df.shape[0]:,} rows x {df.shape[1]} columns")
        print(f"  Memory  : {df.memory_usage(deep=True).sum() / 1024**2:.2f} MB")
        print()
        return df

    def validate_data(self, df: pd.DataFrame) -> dict:
        """
        Validate the dataset for required columns, nulls, and duplicates.

        Returns:
            dict: Validation report.
        """
        print("[DataLoader] Validating dataset...")
        missing_cols = [c for c in self.REQUIRED_COLUMNS if c not in df.columns]
        null_counts = df.isnull().sum()
        null_pct = (null_counts / len(df) * 100).round(2)
        dup_count = df.duplicated().sum()

        print(f"  Missing required columns : {missing_cols if missing_cols else 'None'}")
        print(f"  Duplicate rows           : {dup_count:,}")
        print("\n  Null values per column:")
        has_nulls = False
        for col in df.columns:
            if null_counts[col] > 0:
                print(f"    {col:<25}: {null_counts[col]:>6,} ({null_pct[col]:.2f}%)")
                has_nulls = True
        if not has_nulls:
            print("    No null values found.")
        print()

        return {
            "total_rows": len(df),
            "total_columns": len(df.columns),
            "missing_required_columns": missing_cols,
            "null_counts": null_counts.to_dict(),
            "null_percentages": null_pct.to_dict(),
            "duplicate_rows": int(dup_count),
            "is_valid": len(missing_cols) == 0
        }

    def get_data_summary(self, df: pd.DataFrame) -> dict:
        """
        Print and return a summary of the dataset.

        Returns:
            dict: Summary dictionary.
        """
        print("[DataLoader] Dataset Summary")
        print("=" * 50)
        print(df.head(3).to_string())
        print("\n--- Descriptive Statistics ---")
        print(df.describe().to_string())
        print()

        date_range = {}
        if "Date" in df.columns:
            dates = pd.to_datetime(df["Date"], errors="coerce")
            date_range = {
                "min_date": str(dates.min()),
                "max_date": str(dates.max()),
                "date_span_days": (dates.max() - dates.min()).days
            }
            print(f"  Date range: {date_range['min_date']} to {date_range['max_date']}")
            print(f"  Span      : {date_range['date_span_days']} days")

        return {
            "shape": df.shape,
            "columns": list(df.columns),
            "dtypes": df.dtypes.astype(str).to_dict(),
            "null_counts": df.isnull().sum().to_dict(),
            "date_range": date_range
        }

    def split_by_store(self, df: pd.DataFrame) -> dict:
        """Split dataframe by Store ID."""
        return {sid: grp.reset_index(drop=True)
                for sid, grp in df.groupby("Store ID")}

    def split_by_category(self, df: pd.DataFrame) -> dict:
        """Split dataframe by Category."""
        return {cat: grp.reset_index(drop=True)
                for cat, grp in df.groupby("Category")}


if __name__ == "__main__":
    path = os.path.join(os.path.dirname(__file__), "..", "data", "raw", "retail_store_inventory.csv")
    loader = InventoryDataLoader(os.path.normpath(path))
    df = loader.load_data()
    loader.validate_data(df)
    loader.get_data_summary(df)
