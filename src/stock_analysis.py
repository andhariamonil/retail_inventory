"""
Module 3: Stock Movement Analysis
===================================
Analyzes inventory trends, sales patterns, stockouts, overstocks,
and generates visualizations for stock movement understanding.
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid", palette="muted")


class StockMovementAnalyzer:
    """
    Analyzes stock movements and generates visualization reports.
    """

    def __init__(self, output_dir: str = "outputs/plots"):
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)

    def _save(self, filename: str) -> str:
        path = os.path.join(self.output_dir, filename)
        plt.savefig(path, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"[StockAnalyzer] Plot saved: {path}")
        return path

    def plot_inventory_trends(self, df: pd.DataFrame) -> str:
        """Line plot of average Inventory Level by month."""
        df = df.copy()
        df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
        monthly = df.groupby(df["Date"].dt.to_period("M"))["Inventory Level"].mean()
        monthly.index = monthly.index.astype(str)

        fig, ax = plt.subplots(figsize=(14, 5))
        ax.plot(monthly.index, monthly.values, marker="o", linewidth=2, color="#2196F3")
        ax.fill_between(range(len(monthly)), monthly.values, alpha=0.15, color="#2196F3")
        ax.set_title("Average Inventory Level Over Time (Monthly)", fontsize=14, fontweight="bold")
        ax.set_xlabel("Month")
        ax.set_ylabel("Avg Inventory Level")
        plt.xticks(rotation=45, ha="right")
        plt.tight_layout()
        return self._save("inventory_trends.png")

    def plot_sales_distribution(self, df: pd.DataFrame) -> str:
        """Histogram of Units Sold by Category."""
        categories = sorted(df["Category"].unique()) if "Category" in df.columns else ["All"]
        n = len(categories)
        fig, axes = plt.subplots(1, n, figsize=(5 * n, 4), sharey=False)
        if n == 1:
            axes = [axes]
        for i, cat in enumerate(categories):
            data = df[df["Category"] == cat]["Units Sold"].dropna() if n > 1 else df["Units Sold"].dropna()
            axes[i].hist(data, bins=30, edgecolor="white",
                         color=sns.color_palette("muted")[i % 6], alpha=0.85)
            axes[i].set_title(cat, fontsize=11)
            axes[i].set_xlabel("Units Sold")
        fig.suptitle("Units Sold Distribution by Category", fontsize=13, fontweight="bold")
        plt.tight_layout()
        return self._save("sales_distribution.png")

    def plot_stock_heatmap(self, df: pd.DataFrame) -> str:
        """Heatmap of average Inventory Level by Store ID vs Category."""
        pivot = df.pivot_table(
            values="Inventory Level", index="Store ID", columns="Category", aggfunc="mean"
        )
        fig, ax = plt.subplots(figsize=(max(10, len(pivot.columns) * 2), max(6, len(pivot) * 0.6)))
        sns.heatmap(pivot, annot=True, fmt=".0f", cmap="YlOrRd", linewidths=0.5, ax=ax)
        ax.set_title("Avg Inventory Level: Store vs Category", fontsize=13, fontweight="bold")
        plt.tight_layout()
        return self._save("stock_heatmap.png")

    def plot_demand_vs_supply(self, df: pd.DataFrame) -> str:
        """Scatter plot of Demand Forecast vs Units Sold colored by Region."""
        fig, ax = plt.subplots(figsize=(10, 6))
        regions = sorted(df["Region"].unique()) if "Region" in df.columns else ["All"]
        palette = sns.color_palette("Set2", len(regions))
        for i, region in enumerate(regions):
            sub = df[df["Region"] == region] if "Region" in df.columns else df
            ax.scatter(sub["Demand Forecast"], sub["Units Sold"],
                       label=region, alpha=0.5, s=20, color=palette[i])
        max_val = max(df["Demand Forecast"].max(), df["Units Sold"].max())
        ax.plot([0, max_val], [0, max_val], "k--", alpha=0.5, label="Perfect Forecast")
        ax.set_title("Demand Forecast vs Units Sold by Region", fontsize=13, fontweight="bold")
        ax.set_xlabel("Demand Forecast")
        ax.set_ylabel("Units Sold")
        ax.legend(loc="upper left", fontsize=9)
        plt.tight_layout()
        return self._save("demand_vs_supply.png")

    def plot_replenishment_analysis(self, df: pd.DataFrame) -> str:
        """Bar chart of average Units Ordered by Category."""
        avg_ordered = df.groupby("Category")["Units Ordered"].mean().sort_values(ascending=False)
        fig, ax = plt.subplots(figsize=(10, 5))
        bars = ax.bar(avg_ordered.index, avg_ordered.values,
                      color=sns.color_palette("Blues_d", len(avg_ordered)))
        ax.bar_label(bars, fmt="%.1f", padding=3)
        ax.set_title("Average Units Ordered by Category", fontsize=13, fontweight="bold")
        ax.set_xlabel("Category")
        ax.set_ylabel("Avg Units Ordered")
        plt.tight_layout()
        return self._save("replenishment_analysis.png")

    def analyze_stock_movements(self, df: pd.DataFrame) -> pd.DataFrame:
        """Compute descriptive statistics for key numeric columns."""
        cols = [c for c in ["Inventory Level", "Units Sold", "Units Ordered", "Demand Forecast", "Price"] if c in df.columns]
        stats = df[cols].agg(["mean", "std", "min", "max", "skew"]).T
        stats.columns = ["Mean", "Std", "Min", "Max", "Skewness"]
        print("\n[StockAnalyzer] Stock Movement Statistics:")
        print(stats.round(2).to_string())
        return stats.round(2)

    def detect_stockouts(self, df: pd.DataFrame) -> pd.DataFrame:
        """Detect rows where Inventory Level < Units Sold."""
        stockouts = df[df["Inventory Level"] < df["Units Sold"]].copy()
        print(f"[StockAnalyzer] Stockout events: {len(stockouts):,} ({len(stockouts)/len(df)*100:.2f}%)")
        return stockouts

    def detect_overstock(self, df: pd.DataFrame, threshold: float = 2.0) -> pd.DataFrame:
        """Detect rows where Inventory Level > threshold * Demand Forecast."""
        overstock = df[df["Inventory Level"] > threshold * df["Demand Forecast"]].copy()
        print(f"[StockAnalyzer] Overstock events: {len(overstock):,} ({len(overstock)/len(df)*100:.2f}%)")
        return overstock

    def generate_movement_report(self, df: pd.DataFrame) -> dict:
        """Generate full stock movement report with all analyses and plots."""
        print("\n[StockAnalyzer] Generating full movement report...")
        report = {
            "stats":              self.analyze_stock_movements(df),
            "stockouts":          self.detect_stockouts(df),
            "overstock":          self.detect_overstock(df),
            "plot_trends":        self.plot_inventory_trends(df),
            "plot_sales":         self.plot_sales_distribution(df),
            "plot_heatmap":       self.plot_stock_heatmap(df),
            "plot_demand_supply": self.plot_demand_vs_supply(df),
            "plot_replenishment": self.plot_replenishment_analysis(df),
        }
        print("[StockAnalyzer] Report complete.\n")
        return report


if __name__ == "__main__":
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

    p = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", "data", "processed", "processed_inventory.csv"))
    if not os.path.exists(p):
        p = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", "data", "raw", "retail_store_inventory.csv"))
    df = pd.read_csv(p)

    out = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", "outputs", "plots"))
    analyzer = StockMovementAnalyzer(output_dir=out)
    report = analyzer.generate_movement_report(df)
