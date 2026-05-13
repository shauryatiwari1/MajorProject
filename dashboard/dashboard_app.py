from pathlib import Path
import json
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "Integrated_Sales_Data.csv"
RESULT_PATH = Path(__file__).resolve().parent / "demo_results.json"
ANALYSIS_PATH = Path(__file__).resolve().parent / "module_analysis.md"


def load_data():
    if not DATA_PATH.exists():
        st.error(f"Integrated dataset not found at {DATA_PATH}. Run the integration script first.")
        st.stop()
    df = pd.read_csv(DATA_PATH)
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
    return df


def load_results():
    if not RESULT_PATH.exists():
        return None
    with open(RESULT_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def build_high_level_summary(df):
    numeric = df.select_dtypes(include=["number"]).columns.tolist()
    categorical = df.select_dtypes(include=["object"]).columns.tolist()
    missing = df.isnull().sum().sort_values(ascending=False).to_dict()
    return {
        "shape": df.shape,
        "numeric_cols": numeric,
        "categorical_cols": categorical,
        "missing": missing,
        "source_counts": df["source"].value_counts().to_dict() if "source" in df.columns else {},
    }


def plot_sales_trend(df):
    if "date" not in df.columns:
        return None
    df_plot = df[df["source"] == "Walmart"].copy()
    df_plot = df_plot[df_plot["date"].notna()]
    df_plot = df_plot.groupby("date")["sales"].sum().reset_index()
    fig = px.line(df_plot, x="date", y="sales", title="Walmart Aggregate Sales Over Time")
    fig.update_layout(xaxis_title="Date", yaxis_title="Sales")
    return fig


def plot_feature_distribution(df):
    if "product_category" in df.columns:
        top_categories = df["product_category"].value_counts().nlargest(10).reset_index()
        top_categories.columns = ["product_category", "count"]
        fig = px.bar(top_categories, x="product_category", y="count", title="Top Product Categories")
        fig.update_layout(xaxis_title="Product Category", yaxis_title="Count")
        return fig
    return None


def plot_experiment_forecast(experiment):
    if experiment["type"] != "aggregate":
        return None
    actual = pd.Series(experiment.get("actual", {})).sort_index()
    forecast = pd.Series(experiment.get("forecast", {})).sort_index()
    if actual.empty or forecast.empty:
        return None
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=actual.index, y=actual.values, mode="lines+markers", name="Actual"))
    fig.add_trace(go.Scatter(x=forecast.index, y=forecast.values, mode="lines+markers", name="Forecast"))
    fig.update_layout(title=f"Forecast vs Actual: {experiment['name']}", xaxis_title="Date", yaxis_title="Sales")
    return fig


def main():
    st.set_page_config(page_title="Sales Forecast Demo Dashboard", layout="wide")
    st.title("Sales Forecast Demo Dashboard")
    st.markdown("This dashboard summarizes the project, the model experiments, and the data features used by different optimization paths.")

    df = load_data()
    results = load_results()

    col1, col2 = st.columns([2, 1])
    with col1:
        st.header("Data Overview")
        summary = build_high_level_summary(df)
        st.metric("Rows", summary["shape"][0])
        st.metric("Columns", summary["shape"][1])
        st.write("**Numeric columns:**", summary["numeric_cols"])
        st.write("**Categorical columns:**", summary["categorical_cols"])
    with col2:
        st.header("Source counts")
        st.write(summary["source_counts"])
        st.write("**Missing value counts**")
        missing_df = pd.DataFrame(list(summary["missing"].items()), columns=["column", "missing_count"]).query("missing_count > 0")
        st.dataframe(missing_df)

    st.markdown("---")
    st.header("Exploratory Insights")
    sales_fig = plot_sales_trend(df)
    if sales_fig is not None:
        st.plotly_chart(sales_fig, use_container_width=True)
    feature_fig = plot_feature_distribution(df)
    if feature_fig is not None:
        st.plotly_chart(feature_fig, use_container_width=True)

    st.markdown("---")
    st.header("Project Analysis")
    if ANALYSIS_PATH.exists():
        analysis_text = ANALYSIS_PATH.read_text(encoding="utf-8")
        st.markdown(analysis_text)
    else:
        st.write("Module analysis not found.")

    st.markdown("---")
    st.header("Experiment Results")
    if results is None:
        st.warning("No demo results found. Run `build_demo.py` first to create experiment output.")
        st.stop()

    experiments = results.get("experiments", [])
    exp_names = [exp["name"] for exp in experiments]
    selected = st.selectbox("Select experiment", exp_names)
    experiment = next((exp for exp in experiments if exp["name"] == selected), None)

    if experiment is not None:
        st.subheader(f"Experiment: {experiment['name']}")
        st.write("**Type:**", experiment.get("type"))
        if experiment.get("epochs") is not None:
            st.write("**Epochs:**", experiment.get("epochs"))
        if experiment.get("metrics") is not None:
            st.write(experiment["metrics"])
        fig = plot_experiment_forecast(experiment)
        if fig is not None:
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Selected experiment does not contain aggregate forecast data for plotting.")

    st.markdown("---")
    st.header("Observations")
    st.markdown(
        "- The repository contains multiple forecast strategies with different model families and data scope.\n"
        "- Baseline forecasts use raw aggregate Walmart sales only.\n"
        "- Global experiments use many store-level series together.\n"
        "- Optimized experiments add lag features, rolling statistics, and static store-level covariates.\n"
        "- Different epochs, different features, and different training scopes are meant to show how forecast performance changes as complexity increases."
    )


if __name__ == "__main__":
    main()
