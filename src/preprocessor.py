"""
Module 2: Inventory Data Preprocessing
=======================================
Handles date parsing, missing value imputation, encoding, scaling,
outlier detection/capping, and the full preprocessing pipeline.
"""

import os
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler


class InventoryPreprocessor:
    """
    Full preprocessing pipeline for retail inventory data.
    """

    CATEGORICAL_COLS = ["Category", "Region", "Weather Condition", "Seasonality"]
    NUMERIC_COLS = [
        "Inventory Level", "Units Sold", "Units Ordered",
        "Demand Forecast", "Price", "Discount", "Competitor Pricing"
    ]

    def __init__(self):
        self.encoders: dict = {}
        self.scalers: dict = {}

    def parse_dates(self, df: pd.DataFrame) -> pd.DataFrame:
        """Parse Date column and extract Year, Month, Day, DayOfWeek, WeekOfYear, Quarter."""
        df = df.copy()
        df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
        df["Year"]       = df["Date"].dt.year
        df["Month"]      = df["Date"].dt.month
        df["Day"]        = df["Date"].dt.day
        df["DayOfWeek"]  = df["Date"].dt.dayofweek
        df["WeekOfYear"] = df["Date"].dt.isocalendar().week.astype(int)
        df["Quarter"]    = df["Date"].dt.quarter
        print("[Preprocessor] Date columns extracted: Year, Month, Day, DayOfWeek, WeekOfYear, Quarter")
        return df

    def handle_missing_values(self, df: pd.DataFrame) -> pd.DataFrame:
        """Impute missing values: median for numeric, mode for categorical."""
        df = df.copy()
        before = df.isnull().sum().sum()
        for col in df.columns:
            if df[col].isnull().sum() == 0:
                continue
            if pd.api.types.is_numeric_dtype(df[col]):
                df[col].fillna(df[col].median(), inplace=True)
            else:
                mode_val = df[col].mode()
                if len(mode_val) > 0:
                    df[col].fillna(mode_val[0], inplace=True)
        after = df.isnull().sum().sum()
        print(f"[Preprocessor] Missing values: {before} -> {after}")
        return df

    def remove_duplicates(self, df: pd.DataFrame) -> pd.DataFrame:
        """Remove exact duplicate rows."""
        before = len(df)
        df = df.drop_duplicates().reset_index(drop=True)
        print(f"[Preprocessor] Duplicates removed: {before - len(df)} ({before} -> {len(df)} rows)")
        return df

    def encode_categoricals(self, df: pd.DataFrame) -> pd.DataFrame:
        """Label-encode categorical columns (adds _encoded suffix columns)."""
        df = df.copy()
        for col in self.CATEGORICAL_COLS:
            if col not in df.columns:
                continue
            le = LabelEncoder()
            df[col + "_encoded"] = le.fit_transform(df[col].astype(str))
            self.encoders[col] = le
            print(f"[Preprocessor] Encoded '{col}': {list(le.classes_)}")
        return df

    def scale_features(self, df: pd.DataFrame, feature_cols: list = None) -> pd.DataFrame:
        """Standard-scale numeric features (adds _scaled suffix columns)."""
        df = df.copy()
        cols = [c for c in (feature_cols or self.NUMERIC_COLS) if c in df.columns]
        scaler = StandardScaler()
        scaled = scaler.fit_transform(df[cols])
        self.scalers["standard"] = scaler
        scaled_df = pd.DataFrame(scaled, columns=[c + "_scaled" for c in cols], index=df.index)
        df = pd.concat([df, scaled_df], axis=1)
        print(f"[Preprocessor] Scaled {len(cols)} features.")
        return df

    def detect_and_cap_outliers(self, df: pd.DataFrame, cols: list, method: str = "iqr") -> pd.DataFrame:
        """Cap outliers using IQR (1.5x) or Z-score (3-sigma) method."""
        df = df.copy()
        total_capped = 0
        for col in cols:
            if col not in df.columns:
                continue
            if method == "iqr":
                Q1, Q3 = df[col].quantile(0.25), df[col].quantile(0.75)
                IQR = Q3 - Q1
                lower, upper = Q1 - 1.5 * IQR, Q3 + 1.5 * IQR
            else:
                mean, std = df[col].mean(), df[col].std()
                lower, upper = mean - 3 * std, mean + 3 * std
            capped = ((df[col] < lower) | (df[col] > upper)).sum()
            df[col] = df[col].clip(lower=lower, upper=upper)
            total_capped += capped
        print(f"[Preprocessor] Outlier capping ({method}): {total_capped} values capped.")
        return df

    def preprocess_pipeline(self, df: pd.DataFrame) -> pd.DataFrame:
        """Run the full preprocessing pipeline (steps 1-5)."""
        print("\n[Preprocessor] Starting preprocessing pipeline...")
        print(f"  Input shape : {df.shape}")
        df = self.parse_dates(df)
        df = self.handle_missing_values(df)
        df = self.remove_duplicates(df)
        df = self.encode_categoricals(df)
        df = self.detect_and_cap_outliers(df, self.NUMERIC_COLS, method="iqr")
        print(f"  Output shape: {df.shape}")
        print("[Preprocessor] Pipeline complete.\n")
        return df

    def save_processed(self, df: pd.DataFrame, path: str) -> None:
        """Save the processed dataframe to a CSV file."""
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        df.to_csv(path, index=False)
        print(f"[Preprocessor] Saved processed data to: {path}")


if __name__ == "__main__":
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
    from src.data_loader import InventoryDataLoader

    csv_path = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", "data", "raw", "retail_store_inventory.csv"))
    loader = InventoryDataLoader(csv_path)
    df_raw = loader.load_data()

    preprocessor = InventoryPreprocessor()
    df_clean = preprocessor.preprocess_pipeline(df_raw)

    out_path = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", "data", "processed", "processed_inventory.csv"))
    preprocessor.save_processed(df_clean, out_path)
