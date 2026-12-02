# 🛒 Retail Inventory Anomaly Detection System

![Python](https://img.shields.io/badge/Python-3.12-blue?logo=python)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3+-orange?logo=scikit-learn)
![Plotly Dash](https://img.shields.io/badge/Dashboard-Plotly%20Dash-brightgreen?logo=plotly)
![License](https://img.shields.io/badge/License-MIT-lightgrey)

## 📌 Project Abstract

The **Retail Inventory Anomaly Detection System** identifies unusual inventory movements and unexpected stock fluctuations by analyzing historical inventory records. It examines stock availability, sales quantities, replenishment activities, and inventory adjustments to identify irregular patterns. The system helps retail businesses detect potential stock discrepancies and improve inventory monitoring.

**Keywords:** Isolation Forest, DBSCAN, Outlier Detection, Inventory Analytics, Statistical Analysis, Feature Engineering, Retail Analytics

---

## 📂 Folder Structure

```
retail_inventory/
├── retail_store_inventory.csv          ← original dataset
├── main.py                             ← master pipeline runner
├── requirements.txt                    ← project dependencies
├── README.md                           ← this file
│
├── data/
│   ├── raw/
│   │   └── retail_store_inventory.csv  ← copy of raw dataset
│   ├── processed/
│   │   ├── processed_inventory.csv     ← cleaned & encoded data
│   │   └── features_inventory.csv      ← engineered features data
│   └── reports/                        ← analysis report outputs
│
├── src/
│   ├── __init__.py                     ← module exports
│   ├── data_loader.py                  ← Module 1: Dataset Collection
│   ├── preprocessor.py                 ← Module 2: Data Preprocessing
│   ├── stock_analysis.py               ← Module 3: Stock Movement Analysis
│   ├── feature_engineering.py          ← Module 4: Feature Engineering
│   ├── anomaly_detector.py             ← Module 5: Anomaly Detection
│   └── irregularity_identifier.py      ← Module 6: Irregularity Identification
│
├── notebooks/
│   ├── 01_data_collection_and_exploration.ipynb
│   ├── 02_data_preprocessing.ipynb
│   ├── 03_stock_movement_analysis.ipynb
│   ├── 04_feature_engineering.ipynb
│   ├── 05_anomaly_detection_model.ipynb
│   ├── 06_irregularity_identification.ipynb
│   └── 07_dashboard_demo.ipynb
│
├── models/
│   └── isolation_forest.pkl            ← saved trained model
│
├── outputs/
│   ├── plots/                          ← all saved chart PNGs
│   └── anomalies/
│       └── anomaly_report.csv          ← detected anomalies CSV
│
└── dashboard/
    └── app.py                          ← Module 7: Plotly Dash app
```

---

## 🧩 Modules

| # | Module | File | Description |
|---|--------|------|-------------|
| 1 | Inventory Dataset Collection | `src/data_loader.py` | Load, validate, and summarize the raw CSV dataset |
| 2 | Inventory Data Preprocessing | `src/preprocessor.py` | Date parsing, null handling, encoding, outlier capping |
| 3 | Stock Movement Analysis | `src/stock_analysis.py` | Trend plots, stockout/overstock detection, movement stats |
| 4 | Inventory Feature Engineering | `src/feature_engineering.py` | Stock metrics, rolling/lag features, price & temporal features |
| 5 | Anomaly Detection Model | `src/anomaly_detector.py` | Isolation Forest, DBSCAN, Z-score, IQR, ensemble voting |
| 6 | Inventory Irregularity Identification | `src/irregularity_identifier.py` | Classify & report anomaly types, export CSV |
| 7 | Inventory Analytics Dashboard | `dashboard/app.py` | Interactive Plotly Dash app with 4 tabs |

---

## 📊 Dataset Columns

| Column | Type | Description |
|--------|------|-------------|
| `Date` | datetime | Record date |
| `Store ID` | string | Store identifier (e.g. S001) |
| `Product ID` | string | Product identifier (e.g. P0001) |
| `Category` | string | Product category (Groceries, Toys, etc.) |
| `Region` | string | Geographic region (North, South, East, West) |
| `Inventory Level` | int | Current stock quantity |
| `Units Sold` | int | Units sold on that date |
| `Units Ordered` | int | Units ordered for replenishment |
| `Demand Forecast` | float | Forecasted demand |
| `Price` | float | Product selling price |
| `Discount` | float | Discount percentage applied |
| `Weather Condition` | string | Weather on that date (Sunny, Rainy, Cloudy) |
| `Holiday/Promotion` | int | 1 = Holiday or Promotion day, 0 = Normal |
| `Competitor Pricing` | float | Competitor's price for same product |
| `Seasonality` | string | Season (Summer, Winter, Autumn, Spring) |

---

## ⚙️ Installation

```bash
# 1. Clone or download the project
cd retail_inventory

# 2. Create a virtual environment (recommended)
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # Linux/Mac

# 3. Install dependencies
pip install -r requirements.txt

# 4. Ensure dataset is in place
# retail_store_inventory.csv should be in the project root
```

---

## 🚀 How to Run

### Option A — Run Notebooks Step-by-Step (Recommended for learning)

```bash
jupyter notebook
```

| Order | Notebook | Module |
|-------|----------|--------|
| 1 | `01_data_collection_and_exploration.ipynb` | Data Collection |
| 2 | `02_data_preprocessing.ipynb` | Preprocessing |
| 3 | `03_stock_movement_analysis.ipynb` | Stock Analysis |
| 4 | `04_feature_engineering.ipynb` | Feature Engineering |
| 5 | `05_anomaly_detection_model.ipynb` | Anomaly Detection |
| 6 | `06_irregularity_identification.ipynb` | Irregularity ID |
| 7 | `07_dashboard_demo.ipynb` | Dashboard Demo |

### Option B — Run Full Pipeline at Once

```bash
python main.py
# or with custom data path:
python main.py --data data/raw/retail_store_inventory.csv
```

### Option C — Launch Interactive Dashboard

```bash
python dashboard/app.py
```

Open your browser at: **http://127.0.0.1:8050**

> Run `main.py` first to generate processed data and anomaly reports before launching the dashboard.

---

## 🤖 Algorithms Used

| Algorithm | Type | Purpose |
|-----------|------|---------|
| **Isolation Forest** | Unsupervised ML | Primary anomaly detector via random partitioning |
| **DBSCAN** | Clustering | Density-based — noise points are anomalies |
| **Z-Score** | Statistical | Flags records deviating > 3σ from mean |
| **IQR** | Statistical | Flags records outside 1.5×IQR fences |
| **Ensemble Voting** | Combination | Majority vote across all 4 methods |

---

## 📤 Outputs

| Output | Location | Description |
|--------|----------|-------------|
| Processed dataset | `data/processed/processed_inventory.csv` | Cleaned, encoded data |
| Feature dataset | `data/processed/features_inventory.csv` | All engineered features |
| Trained model | `models/isolation_forest.pkl` | Saved Isolation Forest |
| Anomaly report | `outputs/anomalies/anomaly_report.csv` | All detected anomalies |
| Plots | `outputs/plots/*.png` | All visualizations |

---

## 🛠️ Tech Stack

| Tool | Version | Purpose |
|------|---------|---------|
| Python | 3.12 | Core language |
| pandas | ≥2.0 | Data manipulation |
| numpy | ≥1.24 | Numerical computing |
| scikit-learn | ≥1.3 | ML algorithms |
| matplotlib / seaborn | ≥3.7 / ≥0.12 | Static visualizations |
| plotly / dash | ≥5.15 / ≥2.11 | Interactive dashboard |
| joblib | ≥1.3 | Model persistence |
| scipy | ≥1.11 | Statistical functions |
