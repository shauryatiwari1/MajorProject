# Project Module Analysis

This document summarizes each Python module in the repository and explains what was done, what was researched, and what was observed.

## `integrate_sales_data.py`

- Purpose: create a unified `Integrated_Sales_Data.csv` by combining `bigmart.csv` and `Walmart.csv`.
- Key steps:
  - renames columns to a common schema
  - coerces `date` to datetime
  - ensures both datasets have identical columns
  - fills missing categorical values with `Unknown`
  - imputes numeric fields with `IterativeImputer` and fills fully-missing columns with zero
  - encodes `product_category` and `store_id` using `TargetEncoder`
  - saves the combined dataset
- Observation: this is the central ETL step used by most forecasting scripts.

## `compare_nbeats_integrated_vs_walmart.py`

- Purpose: another integration script focused on comparing source data prior to modeling.
- Key steps:
  - loads both datasets and renames columns for compatibility
  - imputes missing values and encodes categories
  - saves the combined dataset as `Integrated_Sales_Data.csv`
- Observation: similar integration logic exists twice in the repo; this script is a second integration path.

## `eda_integrated_data.py`

- Purpose: exploratory data analysis for the integrated dataset.
- Key steps:
  - prints dataset shape, dtypes, missing values, unique source values
  - generates plots for:
    - sales distribution and statistics
    - source comparison
    - categorical analysis of top categories
    - numerical correlation heatmap
    - outlier detection
- Observation: the EDA script is comprehensive and produces multiple saved PNG reports in `eda_plots/`.

## `darts_nbeats_model.py`

- Purpose: baseline Darts N-BEATS forecast on aggregate Walmart sales.
- Key details:
  - uses only Walmart rows with valid dates
  - aggregates sales by date into a univariate series
  - trains NBEATS for `n_epochs=10`
  - produces `darts_nbeats_forecast.png`
- Observation: this is the simplest N-BEATS usage in the project.

## `darts_lagllama_model.py`

- Purpose: baseline Darts Lag-Llama forecast on aggregate Walmart sales.
- Key details:
  - identical data preparation to `darts_nbeats_model.py`
  - trains `LagLlamaModel` for `n_epochs=10`
  - saves `darts_lagllama_forecast.png`
- Observation: this shows an alternative architecture for the same raw data.

## `prophet_forecast.py`

- Purpose: Prophet forecast baseline on aggregated Walmart sales.
- Key details:
  - prepares `ds` and `y` columns for Prophet
  - fits the model and predicts 12 future periods
  - saves `prophet_forecast.png`
- Observation: provides a classical time-series baseline for comparison.

## `nbeats_global_integrated.py`

- Purpose: train a global N-BEATS model across multiple store series.
- Key details:
  - builds per-store time series from integrated data
  - trains a global NBEATS model on all store series simultaneously
  - compares aggregated global forecast against aggregate-only baseline
  - saves forecast and metric comparison plots
- Observation: this explores whether multi-series training improves aggregated accuracy.

## `nbeats_optimized.py`

- Purpose: optimized ensemble modeling with feature engineering.
- Key details:
  - builds per-store sales series and covariates
  - computes lag features (`lag_1`, `lag_7`) and rolling mean
  - constructs static store-level features like `avg_price`, `promo_rate`, `holiday_rate`
  - trains an ensemble of NBEATS models with checkpointing and early stopping
  - compares ensemble output vs aggregate baseline
  - saves annotated plots in `plots/`
- Observation: this is the most feature-rich and optimized experiment in the repo.

## `nbeats_with_static_features.py`

- Purpose: global NBEATS model with static covariates.
- Key details:
  - similar per-store dataset construction as `nbeats_optimized.py`
  - uses static store features as repeated past covariates
  - trains a global NBEATS and compares to aggregate baseline
  - saves annotated comparison plots
- Observation: this experiment isolates the effect of static covariates on forecasting performance.

## `nbeats_trial_model.py`

- Purpose: trial of `pytorch-forecasting` NBeats.
- Key details:
  - builds a PyTorch Forecasting `TimeSeriesDataSet`
  - trains a trial NBeats model for one epoch
- Observation: this is an experimental trial using a different library and dataset pipeline.

## `tft_trial_model.py`

- Purpose: proof-of-concept TFT-style forecast using PyTorch Lightning.
- Key details:
  - custom `TimeSeriesDataset` with per-store sequences
  - simple LSTM-based model as a TFT-like architecture
  - trains for a small number of epochs
- Observation: a custom deep learning baseline not using Darts.

## Overall observations

- The repo contains multiple forecast experiments with:
  - different model families (`NBEATS`, `LagLlama`, `Prophet`, PyTorch Forecasting, custom LSTM)
  - different scopes (`aggregate Walmart`, `global per-store`, `ensemble`, `static features`)
  - different feature engineering strategies
  - different optimization focus and evaluation workflows
- The strongest narrative for a demo is:
  1. data integration
  2. exploratory analysis
  3. baseline forecasting
  4. feature-enhanced / ensemble forecasting
  5. result comparison and observations
