"""
Retail Inventory Anomaly Detection System — Master Pipeline
===========================================================
Run: python main.py
     python main.py --data data/raw/retail_store_inventory.csv
"""

import os
import sys
import shutil
import argparse

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from src.data_loader             import InventoryDataLoader
from src.preprocessor            import InventoryPreprocessor
from src.stock_analysis          import StockMovementAnalyzer
from src.feature_engineering     import InventoryFeatureEngineer
from src.anomaly_detector        import InventoryAnomalyDetector
from src.irregularity_identifier import IrregularityIdentifier

BANNER = r"""
╔══════════════════════════════════════════════════════════════╗
║   RETAIL INVENTORY ANOMALY DETECTION SYSTEM  v1.0.0         ║
║   Isolation Forest | DBSCAN | Z-Score | IQR | Ensemble      ║
╚══════════════════════════════════════════════════════════════╝
"""


def ensure_dirs():
    for d in ["data/raw", "data/processed", "data/reports",
              "models", "outputs/plots", "outputs/anomalies"]:
        os.makedirs(os.path.join(ROOT, d), exist_ok=True)


def copy_raw_data(src: str) -> str:
    dest = os.path.join(ROOT, "data", "raw", "retail_store_inventory.csv")
    if not os.path.exists(dest) and os.path.exists(src):
        shutil.copy2(src, dest)
        print(f"[Pipeline] Dataset copied to: {dest}")
    return dest if os.path.exists(dest) else src


def step_header(n: int, title: str):
    print(f"\n{'='*60}\n  STEP {n}: {title}\n{'='*60}")


def main():
    parser = argparse.ArgumentParser(description="Retail Inventory Anomaly Detection Pipeline")
    parser.add_argument("--data", default=os.path.join(ROOT, "retail_store_inventory.csv"),
                        help="Path to raw CSV dataset")
    parser.add_argument("--contamination", type=float, default=0.05,
                        help="Anomaly fraction for Isolation Forest (default: 0.05)")
    args = parser.parse_args()

    print(BANNER)
    ensure_dirs()

    # STEP 1 ─ Data Loading
    step_header(1, "INVENTORY DATASET COLLECTION")
    csv_path = copy_raw_data(args.data)
    if not os.path.exists(csv_path):
        csv_path = os.path.join(ROOT, "data", "raw", "retail_store_inventory.csv")
    if not os.path.exists(csv_path):
        print(f"[ERROR] Dataset not found. Place retail_store_inventory.csv in project root or use --data.")
        sys.exit(1)

    loader = InventoryDataLoader(csv_path)
    df_raw = loader.load_data()
    loader.validate_data(df_raw)
    loader.get_data_summary(df_raw)

    # STEP 2 ─ Preprocessing
    step_header(2, "INVENTORY DATA PREPROCESSING")
    preprocessor = InventoryPreprocessor()
    df_clean = preprocessor.preprocess_pipeline(df_raw)
    processed_path = os.path.join(ROOT, "data", "processed", "processed_inventory.csv")
    preprocessor.save_processed(df_clean, processed_path)

    # STEP 3 ─ Stock Movement Analysis
    step_header(3, "STOCK MOVEMENT ANALYSIS")
    plots_dir = os.path.join(ROOT, "outputs", "plots")
    analyzer  = StockMovementAnalyzer(output_dir=plots_dir)
    report    = analyzer.generate_movement_report(df_clean)
    print(f"[Pipeline] Stockouts : {len(report['stockouts']):,} | Overstocks: {len(report['overstock']):,}")

    # STEP 4 ─ Feature Engineering
    step_header(4, "INVENTORY FEATURE ENGINEERING")
    fe = InventoryFeatureEngineer()
    df_features = fe.engineer_all_features(df_clean)
    feature_cols = fe.get_feature_columns(df_features)
    print(f"[Pipeline] Engineered features: {len(feature_cols)}")
    features_path = os.path.join(ROOT, "data", "processed", "features_inventory.csv")
    df_features.to_csv(features_path, index=False)
    print(f"[Pipeline] Features saved: {features_path}")

    # STEP 5 ─ Anomaly Detection
    step_header(5, "ANOMALY DETECTION MODEL DEVELOPMENT")
    detector = InventoryAnomalyDetector(contamination=args.contamination, random_state=42)
    X, valid_idx, used_feats = detector.prepare_features(df_features, feature_cols)

    if_preds, _    = detector.fit_isolation_forest(X)
    dbscan_labels  = detector.fit_dbscan(X)
    zscore_flags   = detector.fit_zscore(df_features.loc[valid_idx], used_feats)
    iqr_flags      = detector.fit_iqr(df_features.loc[valid_idx], used_feats)
    ensemble_flags = detector.ensemble_anomalies(
        if_preds, dbscan_labels, zscore_flags.values, iqr_flags.values, min_votes=2)

    detector.evaluate_models(df_features.loc[valid_idx], {
        "Isolation Forest": if_preds == -1,
        "DBSCAN":           dbscan_labels == -1,
        "Z-Score":          zscore_flags.values,
        "IQR":              iqr_flags.values,
        "Ensemble":         ensemble_flags,
    })

    model_path = os.path.join(ROOT, "models", "isolation_forest.pkl")
    detector.save_model(detector.if_model, model_path)

    # STEP 6 ─ Irregularity Identification
    step_header(6, "INVENTORY IRREGULARITY IDENTIFICATION")
    anom_dir   = os.path.join(ROOT, "outputs", "anomalies")
    identifier = IrregularityIdentifier(output_dir=anom_dir)

    df_tagged = df_features.copy()
    df_tagged["Anomaly_ensemble"] = False
    df_tagged.loc[valid_idx, "Anomaly_ensemble"] = ensemble_flags

    df_tagged  = identifier.classify_irregularity_type(df_tagged)
    anomaly_df = identifier.generate_full_report(df_tagged)
    print(f"\n[Pipeline] Total anomalies identified: {len(anomaly_df):,}")

    # Done
    print("\n" + "=" * 60)
    print("  PIPELINE COMPLETE!")
    print("=" * 60)
    print(f"\n  Processed data : {processed_path}")
    print(f"  Feature data   : {features_path}")
    print(f"  Trained model  : {model_path}")
    print(f"  Anomaly report : {os.path.join(anom_dir, 'anomaly_report.csv')}")
    print(f"  Plots          : {plots_dir}/")
    print(f"\n  Launch dashboard:")
    print(f"  >>> python dashboard/app.py")
    print(f"  Then open: http://127.0.0.1:8050\n")


if __name__ == "__main__":
    main()
