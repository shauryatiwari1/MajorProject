import warnings
warnings.filterwarnings('ignore')

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from darts import TimeSeries
from darts.models import NBEATSModel
from sklearn.metrics import mean_absolute_error, mean_squared_error

SEED = 42
np.random.seed(SEED)

# Config
INPUT_CHUNK = 24
OUTPUT_CHUNK = 6
N_EPOCHS = 30  # moderate; increase for better accuracy
MIN_SERIES_LENGTH = INPUT_CHUNK + OUTPUT_CHUNK + 10

# Load data
df = pd.read_csv('Integrated_Sales_Data.csv')
if 'date' not in df.columns:
    raise SystemExit("No 'date' column in Integrated_Sales_Data.csv")
df['date'] = pd.to_datetime(df['date'], errors='coerce')
# keep only rows with valid date and sales
df = df[df['date'].notna() & df['sales'].notna()].copy()

# Build per-store series
if 'store_id' not in df.columns:
    df['store_id'] = 'all'

store_groups = df.groupby('store_id')
store_series = {}
for store, g in store_groups:
    s = g.groupby('date')['sales'].sum().reset_index()
    if len(s) >= MIN_SERIES_LENGTH:
        ts = TimeSeries.from_dataframe(s, 'date', 'sales')
        store_series[store] = ts

if not store_series:
    raise SystemExit('No store series with sufficient length found')

print(f'Found {len(store_series)} store series for global training')

# Split each store into train/val and prepare lists
train_series_list = []
val_series_list = []
for store, ts in store_series.items():
    train, val = ts.split_before(0.8)
    # check val length
    if len(val) < OUTPUT_CHUNK:
        continue
    train_series_list.append(train)
    val_series_list.append((store, train, val))

if not train_series_list:
    raise SystemExit('No suitable train/val series after filtering')

# Train global N-BEATS on per-store series
print('Training global N-BEATS model on per-store series (integrated) ...')
global_model = NBEATSModel(input_chunk_length=INPUT_CHUNK,
                          output_chunk_length=OUTPUT_CHUNK,
                          n_epochs=N_EPOCHS,
                          random_state=SEED)
# fit accepts list of series
global_model.fit(train_series_list)

# Forecast per-store val and aggregate
agg_actual = None
agg_pred = None
mae_list = []
rmse_list = []

for store, train_ts, val_ts in val_series_list:
    n = len(val_ts)
    # predict using history (train_ts) as context
    pred_ts = global_model.predict(n=n, series=train_ts)
    # convert to pandas for alignment
    actual = val_ts.pd_series() if hasattr(val_ts, 'pd_series') else (val_ts.to_series() if hasattr(val_ts, 'to_series') else val_ts.to_dataframe().iloc[:,0])
    pred = pred_ts.pd_series() if hasattr(pred_ts, 'pd_series') else (pred_ts.to_series() if hasattr(pred_ts, 'to_series') else pred_ts.to_dataframe().iloc[:,0])
    # align
    idx = actual.index.intersection(pred.index)
    a = actual.loc[idx]
    p = pred.loc[idx]
    if agg_actual is None:
        agg_actual = a.copy()
        agg_pred = p.copy()
    else:
        agg_actual = agg_actual.reindex(agg_actual.index.union(a.index)).fillna(0) + a.reindex(agg_actual.index.union(a.index)).fillna(0)
        agg_pred = agg_pred.reindex(agg_pred.index.union(p.index)).fillna(0) + p.reindex(agg_pred.index.union(p.index)).fillna(0)

# Ensure aligned indices
common_idx = agg_actual.index.intersection(agg_pred.index)
agg_actual = agg_actual.loc[common_idx]
agg_pred = agg_pred.loc[common_idx]

mae_global = mean_absolute_error(agg_actual.values, agg_pred.values)
mse = mean_squared_error(agg_actual.values, agg_pred.values)
rmse_global = float(np.sqrt(mse))
print(f'Global (integrated) aggregated MAE: {mae_global:.2f}, RMSE: {rmse_global:.2f}')

# Baseline: aggregate-only NBEATS (train on aggregated series)
print('Training aggregate-only N-BEATS baseline...')
agg_df = df.groupby('date')['sales'].sum().reset_index()
agg_series = TimeSeries.from_dataframe(agg_df, 'date', 'sales')
train_a, val_a = agg_series.split_before(0.8)
baseline_model = NBEATSModel(input_chunk_length=INPUT_CHUNK,
                            output_chunk_length=OUTPUT_CHUNK,
                            n_epochs=N_EPOCHS,
                            random_state=SEED)
baseline_model.fit(train_a)

n_val = len(val_a)
baseline_pred = baseline_model.predict(n=n_val, series=train_a)
actual_a = val_a.pd_series() if hasattr(val_a, 'pd_series') else (val_a.to_series() if hasattr(val_a, 'to_series') else val_a.to_dataframe().iloc[:,0])
pred_a = baseline_pred.pd_series() if hasattr(baseline_pred, 'pd_series') else (baseline_pred.to_series() if hasattr(baseline_pred, 'to_series') else baseline_pred.to_dataframe().iloc[:,0])
common = actual_a.index.intersection(pred_a.index)
actual_a = actual_a.loc[common]
pred_a = pred_a.loc[common]

mae_baseline = mean_absolute_error(actual_a.values, pred_a.values)
mse = mean_squared_error(actual_a.values, pred_a.values)
rmse_baseline = float(np.sqrt(mse))
print(f'Baseline aggregate MAE: {mae_baseline:.2f}, RMSE: {rmse_baseline:.2f}')

# Plot 1: Integrated aggregated actual vs global forecast
plt.figure(figsize=(12,6))
# plot train agg series
train_agg_series = agg_series.split_before(0.8)[0]
train_agg_series.plot(label='Training Sales', linewidth=2)
# plot actual validation
val_a.plot(label='Actual (Validation)', linewidth=1)
# plot aggregated global forecast (align with val_a index)
# convert agg_pred to TimeSeries for plotting
from darts import TimeSeries as DartsTS
pred_df = pd.DataFrame({'date': agg_pred.index, 'sales': agg_pred.values})
pred_ts = TimeSeries.from_dataframe(pred_df, 'date', 'sales')
pred_ts.plot(label='Global Model Forecast', color='blue', linewidth=2)
plt.axvline(train_agg_series.end_time(), color='red', linestyle='--', label='Train/Forecast Split')
plt.title('Global NBEATS (per-store) Aggregated Forecast vs Actual')
plt.legend()
plt.tight_layout()
# format x-axis without year
all_index = pd.concat([train_agg_series.to_series(), val_a.to_series()]).index
plt.gca().set_xticks(all_index[::max(1, len(all_index)//10)])
plt.gca().set_xticklabels([dt.strftime('%d-%m') for dt in all_index[::max(1, len(all_index)//10)]], rotation=45)
plt.savefig('integrated_global_nbeats_forecast.png', dpi=200)
plt.close()

# Plot 2: metrics comparison
metrics = pd.DataFrame({'Global_Integrated':[mae_global, rmse_global], 'Aggregate_Baseline':[mae_baseline, rmse_baseline]}, index=['MAE','RMSE'])
ax = metrics.plot.bar(figsize=(8,5), rot=0)
plt.title('NBEATS: Global Integrated vs Aggregate Baseline (Lower is better)')
plt.ylabel('Error')
plt.tight_layout()
plt.savefig('nbeats_global_vs_baseline_metrics.png', dpi=200)
plt.close()

print('\nSaved plots: integrated_global_nbeats_forecast.png, nbeats_global_vs_baseline_metrics.png')
print('Done.')
