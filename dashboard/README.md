# Forecast Demo Dashboard

This dashboard package provides an end-to-end demo for the sales forecasting project in `c:\Major Project`.

## What is included

- `dashboard_app.py` — interactive Streamlit dashboard showing:
  - data feature summaries
  - exploratory data analysis
  - experiment comparisons across baseline and feature-enhanced N-BEATS models
  - observed results and metric summaries
- `build_demo.py` — data prep and demo experiment builder that generates results for the dashboard
- `module_analysis.md` — detailed analysis of every Python module in the project
- `requirements.txt` — recommended Python dependencies for the dashboard

## How to use

1. Install dashboard dependencies:

```bash
cd "c:\Major Project\dashboard"
"c:/Major Project/venv/Scripts/python.exe" -m pip install -r requirements.txt
```

2. Generate the demo experiment results:

```bash
"c:/Major Project/venv/Scripts/python.exe" build_demo.py
```

3. Run the dashboard:

```bash
"c:/Major Project/venv/Scripts/python.exe" -m streamlit run dashboard_app.py
```

## Notes

- The demo uses `Integrated_Sales_Data.csv` from the repository root.
- If the integrated dataset is missing, the dashboard will prompt you to run the data integration pipeline.
- The supported experiments are intentionally lightweight so the dashboard can run reasonably quickly.
