"""
Module 4: Inventory Feature Engineering
========================================
Computes stock performance metrics, rolling/lag features,
price features, and temporal features for anomaly detection.
"""

import os
import numpy as np
import pandas as pd


class InventoryFeatureEngineer:
    """
    Engineers features from cleaned retail inventory data.
    """

    def __init__(self):
        self.new_features: list = []

    def compute_stock_metrics(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Compute key stock performance metrics.
        New columns: Stock_Turnover_Rate, Days_of_Supply, Sell_Through_Rate,
                     Replenishment_Rate, Demand_Supply_Gap, Stockout_Risk
        """
        df = df.copy()
        df["Stock_Turnover_Rate"]  = df["Units Sold"] / (df["Inventory Level"] + 1)
        df["Days_of_Supply"]       = df["Inventory Level"] / (df["Units Sold"] + 1)
        df["Sell_Through_Rate"]    = df["Units Sold"] / (df["Units Sold"] + df["Inventory Level"] + 1)
        df["Replenishment_Rate"]   = df["Units Ordered"] / (df["Units Sold"] + 1)
        df["Demand_Supply_Gap"]    = df["Demand Forecast"] - df["Units Sold"]
        df["Stockout_Risk"]        = (df["Inventory Level"] < df["Units Sold"]).astype(int)
        new = ["Stock_Turnover_Rate", "Days_of_Supply", "Sell_Through_Rate",
               "Replenishment_Rate", "Demand_Supply_Gap", "Stockout_Risk"]
        self.new_features.extend(new)
        print(f"[FeatureEngineer] Stock metrics added: {new}")
        return df

    def compute_rolling_features(self, df: pd.DataFrame, windows: list = None) -> pd.DataFrame:
        """Compute rolling mean and std per Store+Product group for key columns."""
        windows = windows or [7, 14, 30]
        df = df.copy()
        roll_cols = ["Inventory Level", "Units Sold", "Units Ordered"]
        new = []
        for window in windows:
            for col in roll_cols:
                if col not in df.columns:
                    continue
                mean_col = f"{col}_roll_mean_{window}d"
                std_col  = f"{col}_roll_std_{window}d"
                df[mean_col] = (
                    df.groupby(["Store ID", "Product ID"])[col]
                    .transform(lambda x: x.rolling(window, min_periods=1).mean())
                )
                df[std_col] = (
                    df.groupby(["Store ID", "Product ID"])[col]
                    .transform(lambda x: x.rolling(window, min_periods=1).std().fillna(0))
                )
                new.extend([mean_col, std_col])
        self.new_features.extend(new)
        print(f"[FeatureEngineer] Rolling features added: {len(new)} columns (windows={windows})")
        return df

    def compute_lag_features(self, df: pd.DataFrame, lags: list = None) -> pd.DataFrame:
        """Compute lag features for Inventory Level and Units Sold."""
        lags = lags or [1, 7, 14]
        df = df.copy()
        new = []
        for lag in lags:
            for col in ["Inventory Level", "Units Sold"]:
                if col not in df.columns:
                    continue
                lag_col = f"{col}_lag_{lag}"
                df[lag_col] = (
                    df.groupby(["Store ID", "Product ID"])[col]
                    .transform(lambda x: x.shift(lag))
                )
                new.append(lag_col)
        self.new_features.extend(new)
        print(f"[FeatureEngineer] Lag features added: {len(new)} columns (lags={lags})")
        return df

    def compute_price_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Compute Price_Discount_Ratio and Price_vs_Competitor."""
        df = df.copy()
        df["Price_Discount_Ratio"] = df["Price"] * (1 - df["Discount"] / 100)
        df["Price_vs_Competitor"]  = df["Price"] - df["Competitor Pricing"]
        new = ["Price_Discount_Ratio", "Price_vs_Competitor"]
        self.new_features.extend(new)
        print(f"[FeatureEngineer] Price features added: {new}")
        return df

    def compute_temporal_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Compute Is_Weekend, Is_Holiday, Is_Peak_Season."""
        df = df.copy()
        if "DayOfWeek" in df.columns:
            df["Is_Weekend"] = (df["DayOfWeek"] >= 5).astype(int)
        elif "Date" in df.columns:
            df["Is_Weekend"] = (pd.to_datetime(df["Date"]).dt.dayofweek >= 5).astype(int)
        else:
            df["Is_Weekend"] = 0

        df["Is_Holiday"]     = df.get("Holiday/Promotion", pd.Series(0, index=df.index)).astype(int)
        df["Is_Peak_Season"] = df.get("Seasonality", pd.Series("", index=df.index)).isin(
            ["Summer", "Winter"]).astype(int)

        new = ["Is_Weekend", "Is_Holiday", "Is_Peak_Season"]
        self.new_features.extend(new)
        print(f"[FeatureEngineer] Temporal features added: {new}")
        return df

    def engineer_all_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Run the full feature engineering pipeline."""
        print("\n[FeatureEngineer] Starting feature engineering pipeline...")
        original_cols = len(df.columns)
        df = self.compute_stock_metrics(df)
        df = self.compute_rolling_features(df)
        df = self.compute_lag_features(df)
        df = self.compute_price_features(df)
        df = self.compute_temporal_features(df)
        new_cols = len(df.columns) - original_cols
        print(f"\n[FeatureEngineer] Done. {new_cols} new features added. Total: {len(df.columns)} columns.\n")
        return df

    def get_feature_columns(self, df: pd.DataFrame) -> list:
        """Return list of numeric feature column names suitable for modeling."""
        exclude = ["_encoded", "Date", "Store ID", "Product ID",
                   "Category", "Region", "Weather Condition", "Seasonality"]
        return [col for col in df.columns
                if pd.api.types.is_numeric_dtype(df[col])
                and not any(e in col for e in exclude)]


if __name__ == "__main__":
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

    processed_path = os.path.normpath(
        os.path.join(os.path.dirname(__file__), "..", "data", "processed", "processed_inventory.csv"))
    df = pd.read_csv(processed_path)

    fe = InventoryFeatureEngineer()
    df_features = fe.engineer_all_features(df)

    out_path = os.path.normpath(
        os.path.join(os.path.dirname(__file__), "..", "data", "processed", "features_inventory.csv"))
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    df_features.to_csv(out_path, index=False)
    print(f"Features saved to: {out_path}")
