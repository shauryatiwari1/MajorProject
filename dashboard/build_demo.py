from pathlib import Path
import json
import pandas as pd
import numpy as np
from darts import TimeSeries
from darts.models import NBEATSModel
from prophet import Prophet

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "Integrated_Sales_Data.csv"
RESULT_PATH = Path(__file__).resolve().parent / "demo_results.json"


def ensure_data_exists():
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Integrated_Sales_Data.csv not found at {DATA_PATH}. "
            "Run integrate_sales_data.py or compare_nbeats_integrated_vs_walmart.py first."
        )


def load_data():
    df = pd.read_csv(DATA_PATH)
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
    return df


def baseline_nbeats(df, n_epochs=10):
    df_walmart = df[(df["source"] == "Walmart") & (df["date"].notnull())].copy()
    df_walmart = df_walmart.sort_values(["store_id", "date"])
    df_agg = df_walmart.groupby("date")["sales"].sum().reset_index()
    ts = TimeSeries.from_dataframe(df_agg, time_col="date", value_cols="sales")
    train, val = ts.split_before(0.8)
    model = NBEATSModel(input_chunk_length=24, output_chunk_length=6, n_epochs=n_epochs, random_state=42)
    model.fit(train, verbose=False)
    forecast = model.predict(n=6)
    return {
        "name": "Baseline NBEATS",
        "type": "aggregate",
        "epochs": n_epochs,
        "metrics": {},
        "forecast": forecast.pd_series().to_dict(),
        "actual": val.pd_series().to_dict(),
    }


def prophet_baseline(df):
    df_walmart = df[(df["source"] == "Walmart") & (df["date"].notnull())].copy()
    df_walmart = df_walmart.sort_values("date")
    df_agg = df_walmart.groupby("date")["sales"].sum().reset_index()
    df_prophet = df_agg.rename(columns={"date": "ds", "sales": "y"})
    m = Prophet()
    m.fit(df_prophet)
    future = m.make_future_dataframe(periods=12)
    forecast = m.predict(future)
    return {
        "name": "Prophet Baseline",
        "type": "aggregate",
        "epochs": None,
        "forecast": forecast.set_index("ds")["yhat"].iloc[-12:].to_dict(),
    }


def global_nbeats(df, n_epochs=15):
    df = df[df["date"].notnull() & df["sales"].notnull()].copy()
    store_series = []
    for store, group in df.groupby("store_id"):
        series = group.groupby("date")["sales"].sum().reset_index()
        if len(series) >= 40:
            store_series.append(TimeSeries.from_dataframe(series, time_col="date", value_cols="sales"))
    if not store_series:
        raise RuntimeError("No valid store series found for global training.")
    model = NBEATSModel(input_chunk_length=24, output_chunk_length=6, n_epochs=n_epochs, random_state=42)
    model.fit(store_series, verbose=False)
    results = []
    for ts in store_series:
        train, val = ts.split_before(0.8)
        if len(val) == 0:
            continue
        forecast = model.predict(n=len(val), series=train)
        actual = val.pd_series()
        pred = forecast.pd_series()
        if len(actual) != len(pred):
            common = actual.index.intersection(pred.index)
            actual = actual.loc[common]
            pred = pred.loc[common]
        results.append({
            "store_id": ts.name if hasattr(ts, "name") else None,
            "actual": actual.to_dict(),
            "predicted": pred.to_dict(),
        })
    return {
        "name": "Global NBEATS",
        "type": "global",
        "epochs": n_epochs,
        "results": results,
    }


def build_summary(df):
    numeric = df.select_dtypes(include=[np.number]).columns.tolist()
    categorical = df.select_dtypes(include=[object]).columns.tolist()
    return {
        "shape": df.shape,
        "numeric_columns": numeric,
        "categorical_columns": categorical,
        "missing_values": df.isnull().sum().to_dict(),
    }


def main():
    ensure_data_exists()
    df = load_data()
    summary = build_summary(df)
    experiments = []
    experiments.append(baseline_nbeats(df, n_epochs=10))
    experiments.append(prophet_baseline(df))
    experiments.append(global_nbeats(df, n_epochs=15))
    payload = {
        "summary": summary,
        "source_counts": df["source"].value_counts().to_dict() if "source" in df.columns else {},
        "experiments": experiments,
    }
    RESULT_PATH.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    print(f"Demo results written to {RESULT_PATH}")


if __name__ == "__main__":
    main()
