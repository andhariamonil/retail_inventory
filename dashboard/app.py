"""
Module 7: Inventory Analytics Dashboard
========================================
Interactive Plotly Dash dashboard for retail inventory anomaly detection.
Tabs: Overview | Stock Analysis | Anomaly Detection | Demand vs Supply
Run: python dashboard/app.py  →  http://127.0.0.1:8050
"""

import os
import sys
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from dash import Dash, html, dcc, dash_table, Input, Output, callback

# ── Resolve project root ─────────────────────────────────────────────────────
ROOT = os.path.normpath(os.path.join(os.path.dirname(__file__), ".."))

# ── Load Data ─────────────────────────────────────────────────────────────────
def load_data():
    processed = os.path.join(ROOT, "data", "processed", "processed_inventory.csv")
    raw       = os.path.join(ROOT, "data", "raw", "retail_store_inventory.csv")
    root_csv  = os.path.join(ROOT, "retail_store_inventory.csv")

    if os.path.exists(processed):
        df = pd.read_csv(processed)
        print(f"[Dashboard] Loaded processed data: {df.shape}")
    elif os.path.exists(raw):
        df = pd.read_csv(raw)
        print(f"[Dashboard] Loaded raw data: {df.shape}")
    elif os.path.exists(root_csv):
        df = pd.read_csv(root_csv)
        print(f"[Dashboard] Loaded root CSV: {df.shape}")
    else:
        raise FileNotFoundError("No dataset found. Run main.py first.")

    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    return df


def load_anomaly_report(df):
    report_path = os.path.join(ROOT, "outputs", "anomalies", "anomaly_report.csv")
    if os.path.exists(report_path):
        anom_df = pd.read_csv(report_path)
        anom_df["Date"] = pd.to_datetime(anom_df["Date"], errors="coerce")
        print(f"[Dashboard] Loaded anomaly report: {anom_df.shape}")
        # Merge anomaly info back to main df
        df["Irregularity_Type"] = "Normal"
        if "Irregularity_Type" in anom_df.columns:
            # Mark anomalous rows in main df
            df["_row_key"] = df["Store ID"].astype(str) + "_" + df["Product ID"].astype(str) + "_" + df["Date"].astype(str)
            anom_df["_row_key"] = anom_df["Store ID"].astype(str) + "_" + anom_df["Product ID"].astype(str) + "_" + anom_df["Date"].astype(str)
            type_map = anom_df.set_index("_row_key")["Irregularity_Type"].to_dict()
            df["Irregularity_Type"] = df["_row_key"].map(type_map).fillna("Normal")
            df.drop(columns=["_row_key"], inplace=True)
        return df
    else:
        df["Irregularity_Type"] = "Normal"
        print("[Dashboard] No anomaly report found. All records marked Normal.")
        return df


# ── Load everything ───────────────────────────────────────────────────────────
df = load_data()
df = load_anomaly_report(df)

CATEGORIES = sorted(df["Category"].dropna().unique().tolist()) if "Category" in df.columns else []
REGIONS    = sorted(df["Region"].dropna().unique().tolist())   if "Region"   in df.columns else []

# ── Colors ────────────────────────────────────────────────────────────────────
COLORS = {
    "primary":    "#1565C0",
    "accent":     "#EF5350",
    "normal":     "#90CAF9",
    "anomaly":    "#EF5350",
    "background": "#F8F9FA",
    "card":       "#FFFFFF",
    "text":       "#212121",
}

# ── Helper: KPI Card ─────────────────────────────────────────────────────────
def kpi_card(title, value, color="#1565C0"):
    return html.Div([
        html.P(title, style={"margin": "0", "fontSize": "13px", "color": "#757575", "fontWeight": "600"}),
        html.H3(str(value), style={"margin": "4px 0 0 0", "color": color, "fontSize": "28px"}),
    ], style={
        "background": "white", "borderRadius": "10px", "padding": "16px 20px",
        "boxShadow": "0 2px 8px rgba(0,0,0,0.08)", "flex": "1", "minWidth": "160px",
        "borderTop": f"4px solid {color}"
    })


# ── KPI Values ────────────────────────────────────────────────────────────────
total_records  = f"{len(df):,}"
total_stores   = df["Store ID"].nunique()   if "Store ID"   in df.columns else "N/A"
total_products = df["Product ID"].nunique() if "Product ID" in df.columns else "N/A"
total_cats     = df["Category"].nunique()   if "Category"   in df.columns else "N/A"
anomaly_pct    = f"{(df['Irregularity_Type'] != 'Normal').sum() / len(df) * 100:.1f}%"

# ── App Layout ────────────────────────────────────────────────────────────────
app = Dash(__name__, suppress_callback_exceptions=True)
app.title = "Retail Inventory Anomaly Detection"

app.layout = html.Div(style={"fontFamily": "'Segoe UI', sans-serif", "background": COLORS["background"], "minHeight": "100vh"}, children=[

    # Header
    html.Div([
        html.H1("🛒 Retail Inventory Anomaly Detection Dashboard",
                style={"margin": "0", "color": "white", "fontSize": "22px", "fontWeight": "700"}),
        html.P("Real-time inventory monitoring | Anomaly detection powered by Isolation Forest & DBSCAN",
               style={"margin": "4px 0 0 0", "color": "rgba(255,255,255,0.8)", "fontSize": "13px"}),
    ], style={
        "background": "linear-gradient(135deg, #1565C0 0%, #0D47A1 100%)",
        "padding": "18px 32px", "boxShadow": "0 2px 8px rgba(0,0,0,0.2)"
    }),

    # Main content
    html.Div(style={"padding": "24px 32px"}, children=[

        dcc.Tabs(id="main-tabs", value="tab-overview", children=[

            # ── TAB 1: OVERVIEW ───────────────────────────────────────────────
            dcc.Tab(label="📊 Overview", value="tab-overview", children=[
                html.Div(style={"padding": "20px 0"}, children=[

                    # KPI Row
                    html.Div([
                        kpi_card("Total Records",   total_records,  "#1565C0"),
                        kpi_card("Stores",          total_stores,   "#388E3C"),
                        kpi_card("Products",        total_products, "#F57C00"),
                        kpi_card("Categories",      total_cats,     "#7B1FA2"),
                        kpi_card("Anomaly Rate",    anomaly_pct,    "#C62828"),
                    ], style={"display": "flex", "gap": "16px", "flexWrap": "wrap", "marginBottom": "24px"}),

                    # Charts row
                    html.Div([
                        html.Div([
                            dcc.Graph(id="overview-inventory-trend"),
                        ], style={"flex": "2", "background": "white", "borderRadius": "10px",
                                  "padding": "16px", "boxShadow": "0 2px 8px rgba(0,0,0,0.06)"}),

                        html.Div([
                            dcc.Graph(id="overview-sales-by-cat"),
                        ], style={"flex": "1", "background": "white", "borderRadius": "10px",
                                  "padding": "16px", "boxShadow": "0 2px 8px rgba(0,0,0,0.06)"}),
                    ], style={"display": "flex", "gap": "20px"}),
                ])
            ]),

            # ── TAB 2: STOCK ANALYSIS ────────────────────────────────────────
            dcc.Tab(label="📦 Stock Analysis", value="tab-stock", children=[
                html.Div(style={"padding": "20px 0"}, children=[
                    html.Div([
                        html.Label("Filter by Category:", style={"fontWeight": "600"}),
                        dcc.Dropdown(
                            id="stock-category-dropdown",
                            options=[{"label": "All Categories", "value": "ALL"}] +
                                    [{"label": c, "value": c} for c in CATEGORIES],
                            value="ALL", clearable=False,
                            style={"width": "280px"}
                        ),
                    ], style={"marginBottom": "20px", "display": "flex", "alignItems": "center", "gap": "12px"}),

                    html.Div([
                        html.Div([dcc.Graph(id="stock-scatter")],
                                 style={"flex": "1", "background": "white", "borderRadius": "10px",
                                        "padding": "16px", "boxShadow": "0 2px 8px rgba(0,0,0,0.06)"}),
                        html.Div([dcc.Graph(id="stock-boxplot")],
                                 style={"flex": "1", "background": "white", "borderRadius": "10px",
                                        "padding": "16px", "boxShadow": "0 2px 8px rgba(0,0,0,0.06)"}),
                    ], style={"display": "flex", "gap": "20px"}),
                ])
            ]),

            # ── TAB 3: ANOMALY DETECTION ─────────────────────────────────────
            dcc.Tab(label="🔍 Anomaly Detection", value="tab-anomaly", children=[
                html.Div(style={"padding": "20px 0"}, children=[

                    html.Div([
                        html.Div([dcc.Graph(id="anomaly-scatter")],
                                 style={"flex": "2", "background": "white", "borderRadius": "10px",
                                        "padding": "16px", "boxShadow": "0 2px 8px rgba(0,0,0,0.06)"}),
                        html.Div([dcc.Graph(id="anomaly-type-bar")],
                                 style={"flex": "1", "background": "white", "borderRadius": "10px",
                                        "padding": "16px", "boxShadow": "0 2px 8px rgba(0,0,0,0.06)"}),
                    ], style={"display": "flex", "gap": "20px", "marginBottom": "20px"}),

                    html.Div([
                        html.H4("Top 20 Anomalous Records", style={"marginBottom": "12px", "color": COLORS["primary"]}),
                        dash_table.DataTable(
                            id="anomaly-table",
                            columns=[{"name": c, "id": c} for c in
                                     ["Date", "Store ID", "Product ID", "Category", "Region",
                                      "Inventory Level", "Units Sold", "Demand Forecast", "Irregularity_Type"]
                                     if c in df.columns],
                            data=df[df["Irregularity_Type"] != "Normal"].head(20).to_dict("records"),
                            style_cell={"fontSize": "12px", "padding": "8px", "textAlign": "left"},
                            style_header={"backgroundColor": "#1565C0", "color": "white", "fontWeight": "bold"},
                            style_data_conditional=[{
                                "if": {"filter_query": '{Irregularity_Type} = "Stockout Risk"'},
                                "backgroundColor": "#FFEBEE", "color": "#C62828"
                            }],
                            page_size=10, style_table={"overflowX": "auto"},
                        ),
                    ], style={"background": "white", "borderRadius": "10px",
                              "padding": "20px", "boxShadow": "0 2px 8px rgba(0,0,0,0.06)"}),
                ])
            ]),

            # ── TAB 4: DEMAND vs SUPPLY ──────────────────────────────────────
            dcc.Tab(label="📈 Demand vs Supply", value="tab-demand", children=[
                html.Div(style={"padding": "20px 0"}, children=[
                    html.Div([
                        html.Div([dcc.Graph(id="demand-line")],
                                 style={"flex": "2", "background": "white", "borderRadius": "10px",
                                        "padding": "16px", "boxShadow": "0 2px 8px rgba(0,0,0,0.06)"}),
                        html.Div([dcc.Graph(id="demand-heatmap")],
                                 style={"flex": "1", "background": "white", "borderRadius": "10px",
                                        "padding": "16px", "boxShadow": "0 2px 8px rgba(0,0,0,0.06)"}),
                    ], style={"display": "flex", "gap": "20px"}),
                ])
            ]),
        ], style={"fontWeight": "600"}),
    ]),
])


# ── CALLBACKS ─────────────────────────────────────────────────────────────────

@app.callback(Output("overview-inventory-trend", "figure"), Input("main-tabs", "value"))
def update_inventory_trend(_):
    monthly = df.groupby(df["Date"].dt.to_period("M"))["Inventory Level"].mean().reset_index()
    monthly["Date"] = monthly["Date"].astype(str)
    fig = px.line(monthly, x="Date", y="Inventory Level",
                  title="Average Inventory Level — Monthly Trend",
                  markers=True, color_discrete_sequence=["#1565C0"])
    fig.update_layout(margin=dict(t=40, b=20), plot_bgcolor="white",
                      xaxis=dict(tickangle=-45), height=320)
    fig.update_traces(fill="tozeroy", fillcolor="rgba(21,101,192,0.08)")
    return fig


@app.callback(Output("overview-sales-by-cat", "figure"), Input("main-tabs", "value"))
def update_sales_by_cat(_):
    cat_sales = df.groupby("Category")["Units Sold"].sum().sort_values(ascending=False).reset_index()
    fig = px.bar(cat_sales, x="Category", y="Units Sold",
                 title="Total Units Sold by Category",
                 color="Units Sold", color_continuous_scale="Blues")
    fig.update_layout(margin=dict(t=40, b=20), plot_bgcolor="white",
                      showlegend=False, height=320)
    return fig


@app.callback(Output("stock-scatter", "figure"), Output("stock-boxplot", "figure"),
              Input("stock-category-dropdown", "value"))
def update_stock_charts(selected_cat):
    filtered = df if selected_cat == "ALL" else df[df["Category"] == selected_cat]

    fig_scatter = px.scatter(
        filtered.sample(min(5000, len(filtered)), random_state=42),
        x="Units Sold", y="Inventory Level", color="Region",
        title=f"Units Sold vs Inventory Level ({selected_cat})",
        opacity=0.6, height=380
    )
    fig_scatter.update_layout(margin=dict(t=40, b=20), plot_bgcolor="white")

    fig_box = px.box(df, x="Category", y="Inventory Level",
                     title="Inventory Level Distribution by Category",
                     color="Category", height=380)
    fig_box.update_layout(margin=dict(t=40, b=20), plot_bgcolor="white", showlegend=False)

    return fig_scatter, fig_box


@app.callback(Output("anomaly-scatter", "figure"), Output("anomaly-type-bar", "figure"),
              Input("main-tabs", "value"))
def update_anomaly_charts(_):
    sample = df.sample(min(8000, len(df)), random_state=42)
    is_anom = sample["Irregularity_Type"] != "Normal"

    fig_scatter = go.Figure()
    fig_scatter.add_trace(go.Scatter(
        x=sample[~is_anom]["Units Sold"], y=sample[~is_anom]["Inventory Level"],
        mode="markers", name="Normal", marker=dict(color="#90CAF9", size=5, opacity=0.5)
    ))
    fig_scatter.add_trace(go.Scatter(
        x=sample[is_anom]["Units Sold"], y=sample[is_anom]["Inventory Level"],
        mode="markers", name="Anomaly",
        marker=dict(color="#EF5350", size=8, opacity=0.85, symbol="x")
    ))
    fig_scatter.update_layout(title="Anomaly Detection: Inventory Level vs Units Sold",
                               plot_bgcolor="white", height=380, margin=dict(t=40, b=20))

    type_counts = df[is_anom & (df["Irregularity_Type"] != "Normal")]["Irregularity_Type"].value_counts().reset_index()
    type_counts.columns = ["Type", "Count"]
    fig_bar = px.bar(type_counts, x="Count", y="Type", orientation="h",
                     title="Anomalies by Type", color="Count",
                     color_continuous_scale="Reds", height=380)
    fig_bar.update_layout(margin=dict(t=40, b=20), plot_bgcolor="white", showlegend=False)

    return fig_scatter, fig_bar


@app.callback(Output("demand-line", "figure"), Output("demand-heatmap", "figure"),
              Input("main-tabs", "value"))
def update_demand_charts(_):
    monthly = df.groupby(df["Date"].dt.to_period("M")).agg(
        {"Demand Forecast": "mean", "Units Sold": "mean"}
    ).reset_index()
    monthly["Date"] = monthly["Date"].astype(str)

    fig_line = go.Figure()
    fig_line.add_trace(go.Scatter(x=monthly["Date"], y=monthly["Demand Forecast"],
                                   name="Demand Forecast", line=dict(color="#1565C0", width=2)))
    fig_line.add_trace(go.Scatter(x=monthly["Date"], y=monthly["Units Sold"],
                                   name="Units Sold", line=dict(color="#EF5350", width=2, dash="dash")))
    fig_line.update_layout(title="Demand Forecast vs Units Sold (Monthly Average)",
                            plot_bgcolor="white", height=380, margin=dict(t=40, b=20),
                            xaxis=dict(tickangle=-45), legend=dict(orientation="h"))

    pivot = df.pivot_table(values="Inventory Level", index="Store ID",
                            columns="Category", aggfunc="mean")
    fig_heat = px.imshow(pivot, text_auto=".0f", color_continuous_scale="YlOrRd",
                          title="Avg Inventory Level: Store vs Category",
                          aspect="auto", height=380)
    fig_heat.update_layout(margin=dict(t=40, b=20))

    return fig_line, fig_heat


# ── Run ───────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("\n" + "=" * 55)
    print("  Retail Inventory Anomaly Detection Dashboard")
    print("  Open: http://127.0.0.1:8050")
    print("=" * 55 + "\n")
    app.run(debug=False, host="127.0.0.1", port=8050)
