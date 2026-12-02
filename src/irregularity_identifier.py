"""
Module 6: Inventory Irregularity Identification
================================================
Tags, classifies, visualizes, and exports detected anomalies
into meaningful irregularity categories for business interpretation.
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid", palette="muted")


class IrregularityIdentifier:
    """
    Classifies detected anomalies into business-interpretable irregularity types.
    """

    def __init__(self, output_dir: str = "outputs/anomalies"):
        self.output_dir = output_dir
        self.plots_dir = os.path.join(os.path.dirname(output_dir), "plots") \
            if os.path.dirname(output_dir) else "outputs/plots"
        os.makedirs(self.output_dir, exist_ok=True)
        os.makedirs(self.plots_dir, exist_ok=True)

    def tag_anomalies(self, df: pd.DataFrame, anomaly_mask, method_name: str = "ensemble") -> pd.DataFrame:
        """Add Anomaly_{method_name} boolean column to dataframe."""
        df = df.copy()
        col_name = f"Anomaly_{method_name}"
        mask = np.array(anomaly_mask, dtype=bool)
        df[col_name] = False
        df.iloc[:len(mask), df.columns.get_loc(col_name)] = mask
        anomaly_count = df[col_name].sum()
        print(f"[IrregularityIdentifier] Anomalies tagged ({col_name}): "
              f"{anomaly_count:,} ({anomaly_count/len(df)*100:.2f}%)")
        return df

    def classify_irregularity_type(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Classify anomalous rows using business rules.
        Priority: Stockout Risk > Overstock > Demand Spike > Supply Shortage > Price Anomaly > Normal Anomaly
        """
        df = df.copy()
        df["Irregularity_Type"] = "Normal"

        anomaly_col = next((c for c in df.columns if c.startswith("Anomaly_")), None)
        if anomaly_col is None:
            print("[IrregularityIdentifier] No anomaly column found. Run tag_anomalies first.")
            return df

        is_anomaly = df[anomaly_col].astype(bool)

        # Apply rules in reverse priority (later = higher priority override)
        df.loc[is_anomaly, "Irregularity_Type"] = "Normal Anomaly"
        df.loc[is_anomaly & (
            (df["Price"] - df["Competitor Pricing"]).abs() > 0.3 * df["Price"]
        ), "Irregularity_Type"] = "Price Anomaly"
        df.loc[is_anomaly & (
            (df["Units Ordered"] < 0.5 * df["Demand Forecast"]) &
            (df["Inventory Level"] < df["Demand Forecast"])
        ), "Irregularity_Type"] = "Supply Shortage"
        df.loc[is_anomaly & (df["Units Sold"] > 2 * df["Demand Forecast"]), "Irregularity_Type"] = "Demand Spike"
        df.loc[is_anomaly & (df["Inventory Level"] > 3 * df["Demand Forecast"]), "Irregularity_Type"] = "Overstock"
        df.loc[is_anomaly & (df["Inventory Level"] < df["Units Sold"]), "Irregularity_Type"] = "Stockout Risk"

        print("\n[IrregularityIdentifier] Irregularity Type Distribution:")
        print(df["Irregularity_Type"].value_counts().to_string())
        return df

    def summarize_anomalies(self, df: pd.DataFrame) -> None:
        """Print a comprehensive anomaly summary report."""
        anomaly_df = df[df["Irregularity_Type"] != "Normal"]
        total, anom_count = len(df), len(anomaly_df)

        print("\n" + "=" * 60)
        print("   INVENTORY ANOMALY SUMMARY REPORT")
        print("=" * 60)
        print(f"  Total records  : {total:,}")
        print(f"  Anomalies found: {anom_count:,} ({anom_count/total*100:.2f}%)")
        print("\n--- By Irregularity Type ---")
        for itype, cnt in anomaly_df["Irregularity_Type"].value_counts().items():
            print(f"  {itype:<20}: {cnt:>5,} ({cnt/total*100:.2f}%)")
        if "Store ID" in anomaly_df.columns:
            print("\n--- Top 5 Stores ---")
            print(anomaly_df["Store ID"].value_counts().head(5).to_string())
        if "Category" in anomaly_df.columns:
            print("\n--- By Category ---")
            print(anomaly_df["Category"].value_counts().to_string())
        print("=" * 60 + "\n")

    def plot_anomalies_scatter(self, df: pd.DataFrame,
                               x: str = "Units Sold", y: str = "Inventory Level") -> str:
        """Scatter plot of normal vs anomalous records."""
        normal  = df[df["Irregularity_Type"] == "Normal"]
        anomaly = df[df["Irregularity_Type"] != "Normal"]
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.scatter(normal[x], normal[y], c="#90CAF9", s=15, alpha=0.4, label=f"Normal ({len(normal):,})")
        ax.scatter(anomaly[x], anomaly[y], c="#EF5350", s=40, alpha=0.7,
                   label=f"Anomaly ({len(anomaly):,})", zorder=5)
        ax.set_xlabel(x); ax.set_ylabel(y)
        ax.set_title(f"Anomaly Detection: {y} vs {x}", fontsize=13, fontweight="bold")
        ax.legend()
        plt.tight_layout()
        path = os.path.join(self.plots_dir, "anomaly_scatter.png")
        plt.savefig(path, dpi=150, bbox_inches="tight"); plt.close()
        print(f"[IrregularityIdentifier] Plot saved: {path}")
        return path

    def plot_irregularity_types(self, df: pd.DataFrame) -> str:
        """Bar chart of anomaly counts by Irregularity_Type."""
        counts = df[df["Irregularity_Type"] != "Normal"]["Irregularity_Type"].value_counts()
        fig, ax = plt.subplots(figsize=(10, 5))
        bars = ax.bar(counts.index, counts.values,
                      color=sns.color_palette("Set2", len(counts)), edgecolor="white")
        ax.bar_label(bars, padding=3)
        ax.set_title("Anomaly Counts by Irregularity Type", fontsize=13, fontweight="bold")
        ax.set_xlabel("Irregularity Type"); ax.set_ylabel("Count")
        plt.xticks(rotation=15, ha="right"); plt.tight_layout()
        path = os.path.join(self.plots_dir, "irregularity_types.png")
        plt.savefig(path, dpi=150, bbox_inches="tight"); plt.close()
        print(f"[IrregularityIdentifier] Plot saved: {path}")
        return path

    def plot_anomaly_timeline(self, df: pd.DataFrame) -> str:
        """Monthly anomaly count line chart."""
        df = df.copy()
        df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
        monthly = df[df["Irregularity_Type"] != "Normal"].groupby(
            df["Date"].dt.to_period("M")).size()
        monthly.index = monthly.index.astype(str)
        fig, ax = plt.subplots(figsize=(14, 5))
        ax.plot(monthly.index, monthly.values, marker="o", color="#EF5350", linewidth=2)
        ax.fill_between(range(len(monthly)), monthly.values, alpha=0.2, color="#EF5350")
        ax.set_title("Monthly Anomaly Count Over Time", fontsize=13, fontweight="bold")
        ax.set_xlabel("Month"); ax.set_ylabel("Anomaly Count")
        plt.xticks(rotation=45, ha="right"); plt.tight_layout()
        path = os.path.join(self.plots_dir, "anomaly_timeline.png")
        plt.savefig(path, dpi=150, bbox_inches="tight"); plt.close()
        print(f"[IrregularityIdentifier] Plot saved: {path}")
        return path

    def export_anomaly_report(self, df: pd.DataFrame, path: str = None) -> str:
        """Export anomalous rows to CSV."""
        if path is None:
            path = os.path.join(self.output_dir, "anomaly_report.csv")
        anomaly_df = df[df["Irregularity_Type"] != "Normal"].copy()
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        anomaly_df.to_csv(path, index=False)
        print(f"[IrregularityIdentifier] Exported: {path} ({len(anomaly_df):,} rows)")
        return path

    def generate_full_report(self, df: pd.DataFrame) -> pd.DataFrame:
        """Generate complete irregularity report with all plots."""
        print("\n[IrregularityIdentifier] Generating full irregularity report...")
        self.summarize_anomalies(df)
        self.plot_anomalies_scatter(df)
        self.plot_irregularity_types(df)
        self.plot_anomaly_timeline(df)
        self.export_anomaly_report(df, os.path.join(self.output_dir, "anomaly_report.csv"))
        print("[IrregularityIdentifier] Done.\n")
        return df[df["Irregularity_Type"] != "Normal"].copy()


if __name__ == "__main__":
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

    p = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", "data", "raw", "retail_store_inventory.csv"))
    df = pd.read_csv(p)

    flags = pd.Series(False, index=df.index)
    for col in ["Inventory Level", "Units Sold"]:
        Q1, Q3 = df[col].quantile(0.25), df[col].quantile(0.75)
        IQR = Q3 - Q1
        flags = flags | ((df[col] < Q1 - 1.5*IQR) | (df[col] > Q3 + 1.5*IQR))

    out = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", "outputs", "anomalies"))
    identifier = IrregularityIdentifier(output_dir=out)
    df = identifier.tag_anomalies(df, flags)
    df = identifier.classify_irregularity_type(df)
    anomaly_df = identifier.generate_full_report(df)
    print(f"Total anomalies: {len(anomaly_df)}")
