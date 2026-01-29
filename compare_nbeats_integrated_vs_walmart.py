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

# Parameters (kept small for a quick trial run)
INPUT_CHUNK = 24
OUTPUT_CHUNK = 6
N_EPOCHS = 6
RANDOM_STATE = SEED

# Load integrated data
df = pd.read_csv("Integrated_Sales_Data.csv")
if 'date' not in df.columns:
    raise SystemExit("Integrated_Sales_Data.csv must contain a 'date' column")

# Keep only rows with valid date and sales
df['date'] = pd.to_datetime(df['date'], errors='coerce')
df_valid = df[df['date'].notna()].copy()
if df_valid.empty:
    raise SystemExit("No rows with valid dates found in Integrated_Sales_Data.csv")

# Aggregate integrated series (sum across sources) by date
series_integrated = df_valid.groupby('date')['sales'].sum().reset_index()
series_integrated = TimeSeries.from_dataframe(series_integrated, 'date', 'sales')

# Aggregate walmart-only series for baseline (if walmart present)
if 'source' in df_valid.columns and 'Walmart' in df_valid['source'].unique():
    df_walmart = df_valid[df_valid['source'] == 'Walmart']
else:
    df_walmart = df_valid.copy()

series_walmart = df_walmart.groupby('date')['sales'].sum().reset_index()
series_walmart = TimeSeries.from_dataframe(series_walmart, 'date', 'sales')

# Helper to convert TimeSeries to pandas Series across Darts versions
def to_pd_series(ts):
    if hasattr(ts, 'pd_series'):
        return ts.pd_series()
    if hasattr(ts, 'to_series'):
        return ts.to_series()
    if hasattr(ts, 'to_dataframe'):
        return ts.to_dataframe().iloc[:,0]
    # fallback
    try:
        return pd.Series(ts.values(), index=ts.time_index)
    except Exception:
        raise RuntimeError('Unable to convert TimeSeries to pandas Series')

# Helper: train, predict, evaluate
def train_and_forecast(series: TimeSeries, model_name: str):
    # split 80/20
    train, val = series.split_before(0.8)
    # train model
    model = NBEATSModel(input_chunk_length=INPUT_CHUNK,
                        output_chunk_length=OUTPUT_CHUNK,
                        n_epochs=N_EPOCHS,
                        random_state=RANDOM_STATE)
    model.fit(train)
    # forecast full validation horizon in rolling manner
    n = len(val)
    forecast = model.predict(n=n)
    
    # align
    actual = to_pd_series(val)
    pred = to_pd_series(forecast)
    # compute metrics on overlapping index
    common_index = actual.index.intersection(pred.index)
    y_true = actual.loc[common_index].values
    y_pred = pred.loc[common_index].values
    mae = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    rmse = float(np.sqrt(mse))
    return {
        'model': model,
        'train': train,
        'val': val,
        'forecast': forecast,
        'mae': mae,
        'rmse': rmse,
    }

print('Training N-BEATS on integrated aggregated series...')
res_int = train_and_forecast(series_integrated, 'Integrated_NBEATS')
print(f"Integrated MAE: {res_int['mae']:.2f}, RMSE: {res_int['rmse']:.2f}")

print('Training N-BEATS on Walmart-only aggregated series...')
res_wal = train_and_forecast(series_walmart, 'Walmart_NBEATS')
print(f"Walmart MAE: {res_wal['mae']:.2f}, RMSE: {res_wal['rmse']:.2f}")

# Plot 1: Integrated prediction
plt.figure(figsize=(12,6))
# plot training
res_int['train'].plot(label='Training Sales', linewidth=2)
# plot actual val
res_int['val'].plot(label='Actual (Validation)', linewidth=1)
# forecast
res_int['forecast'].plot(label='Forecast', color='blue', linewidth=2)
# vertical line at split
plt.axvline(res_int['train'].end_time(), color='red', linestyle='--', label='Train/Forecast Split')
plt.title('NBEATS Forecast on Integrated Aggregated Sales')
plt.legend()
plt.tight_layout()
# format x-axis without year
all_index = pd.concat([to_pd_series(res_int['train']), to_pd_series(res_int['val'])]).index
plt.gca().set_xticks(all_index[::max(1, len(all_index)//10)])
plt.gca().set_xticklabels([dt.strftime('%d-%m') for dt in all_index[::max(1, len(all_index)//10)]], rotation=45)
plt.savefig('integrated_nbeats_forecast.png', dpi=200)
plt.close()

# Plot 2: Comparison bar chart for metrics
metrics = pd.DataFrame({
    'Integrated': [res_int['mae'], res_int['rmse']],
    'Walmart': [res_wal['mae'], res_wal['rmse']]
}, index=['MAE', 'RMSE'])

ax = metrics.plot.bar(figsize=(8,5), rot=0)
plt.title('NBEATS Performance Comparison (Lower is better)')
plt.ylabel('Error')
plt.tight_layout()
plt.savefig('nbeats_metrics_comparison.png', dpi=200)
plt.close()

print('\nPlots saved: integrated_nbeats_forecast.png, nbeats_metrics_comparison.png')
print('Done.')
