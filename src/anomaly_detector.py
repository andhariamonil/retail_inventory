"""
Module 5: Anomaly Detection Model Development
==============================================
Implements Isolation Forest, DBSCAN, Z-Score, IQR methods
and an ensemble voting approach for inventory anomaly detection.
"""

import os
import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import IsolationForest
from sklearn.cluster import DBSCAN
from sklearn.preprocessing import StandardScaler
from scipy import stats as scipy_stats


class InventoryAnomalyDetector:
    """
    Detects anomalies in retail inventory data using multiple algorithms
    with ensemble voting for robust results.
    """

    DEFAULT_FEATURES = [
        "Inventory Level", "Units Sold", "Units Ordered", "Demand Forecast",
        "Price", "Stock_Turnover_Rate", "Days_of_Supply", "Sell_Through_Rate",
        "Replenishment_Rate", "Demand_Supply_Gap"
    ]

    def __init__(self, contamination: float = 0.05, random_state: int = 42):
        """
        Initialize the anomaly detector.

        Args:
            contamination (float): Expected proportion of anomalies (0 to 0.5).
            random_state (int): Random seed for reproducibility.
        """
        self.contamination = contamination
        self.random_state = random_state
        self.if_model = None
        self.scaler = None

    def prepare_features(self, df: pd.DataFrame, feature_cols: list = None):
        """
        Select and prepare feature matrix for modeling.

        Args:
            df (pd.DataFrame): Input dataframe.
            feature_cols (list): Columns to use (defaults to DEFAULT_FEATURES).

        Returns:
            tuple: (X ndarray, valid_index ndarray)
        """
        if feature_cols is None:
            feature_cols = [c for c in self.DEFAULT_FEATURES if c in df.columns]

        if len(feature_cols) == 0:
            # Fallback: use all numeric columns
            feature_cols = df.select_dtypes(include=[np.number]).columns.tolist()

        feature_df = df[feature_cols].copy()
        valid_mask = feature_df.notna().all(axis=1)
        X = feature_df[valid_mask].values
        valid_index = df.index[valid_mask]

        print(f"[AnomalyDetector] Feature matrix shape: {X.shape}")
        print(f"  Features used: {feature_cols}")
        print(f"  Rows dropped (NaN): {(~valid_mask).sum()}")
        return X, valid_index, feature_cols

    def fit_isolation_forest(self, X: np.ndarray):
        """
        Fit Isolation Forest on the feature matrix.

        Args:
            X (np.ndarray): Feature matrix.

        Returns:
            tuple: (predictions array, anomaly scores array)
                   predictions: -1 = anomaly, 1 = normal
        """
        print("[AnomalyDetector] Fitting Isolation Forest...")
        self.if_model = IsolationForest(
            n_estimators=100,
            contamination=self.contamination,
            random_state=self.random_state,
            n_jobs=-1
        )
        predictions = self.if_model.fit_predict(X)
        scores = self.if_model.score_samples(X)  # negative = more anomalous
        anomaly_count = (predictions == -1).sum()
        print(f"  Isolation Forest anomalies: {anomaly_count:,} ({anomaly_count/len(X)*100:.2f}%)")
        return predictions, scores

    def fit_dbscan(self, X: np.ndarray, eps: float = 0.5, min_samples: int = 5) -> np.ndarray:
        """
        Fit DBSCAN on scaled feature matrix.

        Args:
            X (np.ndarray): Feature matrix.
            eps (float): Neighborhood radius.
            min_samples (int): Minimum samples per cluster.

        Returns:
            np.ndarray: Cluster labels (-1 = noise/anomaly).
        """
        print("[AnomalyDetector] Fitting DBSCAN...")
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        db = DBSCAN(eps=eps, min_samples=min_samples, n_jobs=-1)
        labels = db.fit_predict(X_scaled)

        noise_count = (labels == -1).sum()
        n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
        print(f"  DBSCAN clusters: {n_clusters}, Noise/Anomalies: {noise_count:,} ({noise_count/len(X)*100:.2f}%)")
        return labels

    def fit_zscore(self, df: pd.DataFrame, cols: list, threshold: float = 3.0) -> pd.Series:
        """
        Flag anomalies using Z-score method.

        Args:
            df (pd.DataFrame): Input dataframe.
            cols (list): Numeric columns to check.
            threshold (float): Z-score threshold (default 3.0).

        Returns:
            pd.Series: Boolean series (True = anomaly).
        """
        print("[AnomalyDetector] Computing Z-score anomalies...")
        cols = [c for c in cols if c in df.columns]
        z_scores = df[cols].apply(lambda col: np.abs(scipy_stats.zscore(col.fillna(col.median()))))
        flags = (z_scores > threshold).any(axis=1)
        print(f"  Z-score anomalies: {flags.sum():,} ({flags.sum()/len(df)*100:.2f}%)")
        return flags

    def fit_iqr(self, df: pd.DataFrame, cols: list, factor: float = 1.5) -> pd.Series:
        """
        Flag anomalies using IQR method.

        Args:
            df (pd.DataFrame): Input dataframe.
            cols (list): Numeric columns to check.
            factor (float): IQR multiplier (default 1.5).

        Returns:
            pd.Series: Boolean series (True = anomaly).
        """
        print("[AnomalyDetector] Computing IQR anomalies...")
        cols = [c for c in cols if c in df.columns]
        flags = pd.Series(False, index=df.index)
        for col in cols:
            Q1 = df[col].quantile(0.25)
            Q3 = df[col].quantile(0.75)
            IQR = Q3 - Q1
            lower = Q1 - factor * IQR
            upper = Q3 + factor * IQR
            flags = flags | ((df[col] < lower) | (df[col] > upper))
        print(f"  IQR anomalies: {flags.sum():,} ({flags.sum()/len(df)*100:.2f}%)")
        return flags

    def ensemble_anomalies(
        self,
        if_preds: np.ndarray,
        dbscan_labels: np.ndarray,
        zscore_flags: np.ndarray,
        iqr_flags: np.ndarray,
        min_votes: int = 2
    ) -> np.ndarray:
        """
        Combine predictions from all methods using majority voting.

        Args:
            if_preds: Isolation Forest predictions (-1 = anomaly, 1 = normal).
            dbscan_labels: DBSCAN labels (-1 = anomaly).
            zscore_flags: Z-score boolean flags.
            iqr_flags: IQR boolean flags.
            min_votes (int): Minimum number of methods that must agree (default 2).

        Returns:
            np.ndarray: Boolean array (True = ensemble anomaly).
        """
        votes = (
            (if_preds == -1).astype(int) +
            (dbscan_labels == -1).astype(int) +
            np.array(zscore_flags).astype(int) +
            np.array(iqr_flags).astype(int)
        )
        ensemble = votes >= min_votes
        print(f"[AnomalyDetector] Ensemble anomalies (votes>={min_votes}): "
              f"{ensemble.sum():,} ({ensemble.sum()/len(ensemble)*100:.2f}%)")
        return ensemble

    def evaluate_models(self, df: pd.DataFrame, predictions_dict: dict) -> pd.DataFrame:
        """
        Print a summary table of anomaly counts per method.

        Args:
            df (pd.DataFrame): Input dataframe.
            predictions_dict (dict): Dict of method_name -> bool/int array.

        Returns:
            pd.DataFrame: Evaluation summary.
        """
        rows = []
        for method, preds in predictions_dict.items():
            arr = np.array(preds)
            if arr.dtype != bool:
                is_anomaly = arr == -1
            else:
                is_anomaly = arr
            count = is_anomaly.sum()
            pct = count / len(arr) * 100
            rows.append({"Method": method, "Anomalies": count, "Percentage": f"{pct:.2f}%"})

        result = pd.DataFrame(rows)
        print("\n[AnomalyDetector] Model Evaluation Summary:")
        print(result.to_string(index=False))
        return result

    def save_model(self, model, path: str) -> None:
        """Save a model using joblib."""
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        joblib.dump(model, path)
        print(f"[AnomalyDetector] Model saved to: {path}")

    def load_model(self, path: str):
        """Load a model using joblib."""
        model = joblib.load(path)
        print(f"[AnomalyDetector] Model loaded from: {path}")
        return model


if __name__ == "__main__":
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

    feat_path = os.path.normpath(
        os.path.join(os.path.dirname(__file__), "..", "data", "processed", "features_inventory.csv"))
    if not os.path.exists(feat_path):
        feat_path = os.path.normpath(
            os.path.join(os.path.dirname(__file__), "..", "data", "raw", "retail_store_inventory.csv"))
    df = pd.read_csv(feat_path)

    detector = InventoryAnomalyDetector(contamination=0.05)
    X, valid_idx, feat_cols = detector.prepare_features(df)

    if_preds, if_scores = detector.fit_isolation_forest(X)
    dbscan_labels        = detector.fit_dbscan(X)
    zscore_flags         = detector.fit_zscore(df.loc[valid_idx], feat_cols)
    iqr_flags            = detector.fit_iqr(df.loc[valid_idx], feat_cols)
    ensemble             = detector.ensemble_anomalies(if_preds, dbscan_labels, zscore_flags, iqr_flags)

    detector.evaluate_models(df.loc[valid_idx], {
        "Isolation Forest": if_preds,
        "DBSCAN":           dbscan_labels,
        "Z-Score":          zscore_flags,
        "IQR":              iqr_flags,
        "Ensemble":         ensemble
    })

    model_path = os.path.normpath(
        os.path.join(os.path.dirname(__file__), "..", "models", "isolation_forest.pkl"))
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    detector.save_model(detector.if_model, model_path)
