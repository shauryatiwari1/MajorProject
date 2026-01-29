import warnings
warnings.filterwarnings('ignore')

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from darts import TimeSeries
from darts.models import NBEATSModel
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import StandardScaler
import pytorch_lightning as pl
from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint

SEED = 42
np.random.seed(SEED)

# Config
INPUT_CHUNK = 24
OUTPUT_CHUNK = 6
N_EPOCHS = 500  # increased: run longer to squeeze more accuracy
MIN_SERIES_LENGTH = INPUT_CHUNK + OUTPUT_CHUNK + 10

# Load data
df = pd.read_csv('Integrated_Sales_Data.csv')
if 'date' not in df.columns:
    raise SystemExit("No 'date' column in Integrated_Sales_Data.csv")

# Parse date and filter
df['date'] = pd.to_datetime(df['date'], errors='coerce')
df = df[df['date'].notna() & df['sales'].notna()].copy()

# Ensure necessary columns exist
for col in ['price', 'markdown', 'product_category', 'promo_flag', 'holiday_flag', 'store_id']:
    if col not in df.columns:
        df[col] = 0

# Build per-store series (from dates present, primarily Walmart)
store_groups = df.groupby('store_id')
store_series = {}
store_features = {}
for store, g in store_groups:
    s = g.groupby('date')['sales'].sum().reset_index()
    if len(s) >= MIN_SERIES_LENGTH:
        ts = TimeSeries.from_dataframe(s, 'date', 'sales')
        store_series[store] = ts
        # compute static features from integrated dataset for this store
        feat = {}
        feat['avg_price'] = float(g['price'].replace('Unknown', 0).astype(float).mean()) if 'price' in g.columns else 0.0
        feat['avg_markdown'] = float(g['markdown'].astype(float).mean()) if 'markdown' in g.columns else 0.0
        # product_category may be encoded number or 'Unknown'
        try:
            prod_vals = pd.to_numeric(g['product_category'], errors='coerce')
            feat['prod_mean'] = float(prod_vals.mean()) if not prod_vals.isna().all() else 0.0
        except Exception:
            feat['prod_mean'] = 0.0
        # promo/holiday rates (treat 'Unknown' as 0)
        def to_flag(x):
            if pd.isna(x):
                return 0
            if isinstance(x, str):
                xlow = x.lower()
                if xlow in ['unknown', 'none', 'no', 'false', '0']:
                    return 0
            try:
                return int(float(x))
            except Exception:
                return 0
        feat['promo_rate'] = float(g['promo_flag'].apply(to_flag).mean())
        feat['holiday_rate'] = float(g['holiday_flag'].apply(to_flag).mean())
        store_features[store] = feat

if not store_series:
    raise SystemExit('No store series with sufficient length found')

print(f'Using {len(store_series)} store series with static features')

# prepare lists
stores = list(store_series.keys())
train_list = []
val_list = []
for store in stores:
    ts = store_series[store]
    tr, va = ts.split_before(0.8)
    train_list.append(tr)
    val_list.append((store, tr, va))

# build val series list for early stopping
val_series_list = [va for (_s, _tr, va) in val_list]

# build past_covariates list aligned with train_list
past_cov_list = []
for store, tr in zip(stores, train_list):
    feats = store_features[store]
    # create dataframe with same time index as tr
    idx = tr.time_index
    df_feat = pd.DataFrame({k: np.repeat(v, len(idx)) for k, v in feats.items()}, index=idx)
    df_feat = df_feat.reset_index().rename(columns={'index':'date'})
    # create multivariate TimeSeries
    past_ts = TimeSeries.from_dataframe(df_feat, time_col='date', value_cols=list(feats.keys()))
    past_cov_list.append(past_ts)

# build validation past_covariates list aligned with val_series_list
val_past_cov_list = []
for store, _tr, va in val_list:
    feats = store_features[store]
    idx = va.time_index
    df_feat = pd.DataFrame({k: np.repeat(v, len(idx)) for k, v in feats.items()}, index=idx).reset_index().rename(columns={'index':'date'})
    past_ts = TimeSeries.from_dataframe(df_feat, time_col='date', value_cols=list(feats.keys()))
    val_past_cov_list.append(past_ts)

# Train global NBEATS using past_covariates
print('Training global N-BEATS with past static features...')
early_cb = EarlyStopping(monitor='val_loss', patience=20, mode='min', verbose=True)
ckpt_cb = ModelCheckpoint(dirpath='checkpoints', filename='nbeats_global_best', monitor='val_loss', save_top_k=1, mode='min')
trainer = pl.Trainer(callbacks=[early_cb, ckpt_cb], enable_checkpointing=True, max_epochs=N_EPOCHS, logger=False, precision='64-true')
model = NBEATSModel(input_chunk_length=INPUT_CHUNK,
                    output_chunk_length=OUTPUT_CHUNK,
                    n_epochs=N_EPOCHS,
                    random_state=SEED)
# fit accepts list of series and list of past_covariates; pass val_series and val_past_covariates for early stopping
model.fit(train_list, past_covariates=past_cov_list, val_series=val_series_list, val_past_covariates=val_past_cov_list, trainer=trainer)

# Forecast per-store and aggregate
agg_actual = None
agg_pred = None
for store, tr, va in val_list:
    n = len(va)
    idx = stores.index(store)
    # Build past_covariate for prediction: include history and future n rows
    feats = store_features[store]
    # infer freq
    try:
        freq = tr.time_index.freq
        if freq is None:
            freq = pd.infer_freq(tr.time_index)
    except Exception:
        freq = pd.infer_freq(tr.time_index)
    if freq is None:
        # fallback to median diff
        diffs = np.diff(tr.time_index.values).astype('timedelta64[s]').astype(int)
        sec = int(np.median(diffs))
        freq = f"{sec}S"
    full_index = pd.date_range(start=tr.start_time(), periods=len(tr)+n, freq=freq)
    df_feat = pd.DataFrame({k: np.repeat(v, len(full_index)) for k, v in feats.items()}, index=full_index).reset_index().rename(columns={'index':'date'})
    past_full_ts = TimeSeries.from_dataframe(df_feat, time_col='date', value_cols=list(feats.keys()))
    pred_ts = model.predict(n=n, series=tr, past_covariates=past_full_ts)
    # get pandas series
    actual = va.to_series() if hasattr(va, 'to_series') else va.pd_series()
    pred = pred_ts.to_series() if hasattr(pred_ts, 'to_series') else pred_ts.pd_series()
    common = actual.index.intersection(pred.index)
    a = actual.loc[common]
    p = pred.loc[common]
    if agg_actual is None:
        agg_actual = a.copy()
        agg_pred = p.copy()
    else:
        agg_actual = agg_actual.reindex(agg_actual.index.union(a.index)).fillna(0) + a.reindex(agg_actual.index.union(a.index)).fillna(0)
        agg_pred = agg_pred.reindex(agg_pred.index.union(p.index)).fillna(0) + p.reindex(agg_pred.index.union(p.index)).fillna(0)

# evaluate aggregated
common_idx = agg_actual.index.intersection(agg_pred.index)
agg_actual = agg_actual.loc[common_idx]
agg_pred = agg_pred.loc[common_idx]
mae_global = mean_absolute_error(agg_actual.values, agg_pred.values)
mse = mean_squared_error(agg_actual.values, agg_pred.values)
rmse_global = float(np.sqrt(mse))
print(f'Global with static MAE: {mae_global:.2f}, RMSE: {rmse_global:.2f}')

# compute simple % accuracy relative to mean actual (1 - MAE / mean_actual)
mean_actual = float(np.mean(agg_actual.values)) if len(agg_actual) > 0 else 0.0
if mean_actual <= 0:
    acc_global = 0.0
else:
    acc_global = max(0.0, 1.0 - (mae_global / mean_actual)) * 100.0
print(f'Global approximate accuracy: {acc_global:.2f}% (1 - MAE/mean_actual)')

# Baseline aggregate-only
agg_df = df.groupby('date')['sales'].sum().reset_index()
agg_series = TimeSeries.from_dataframe(agg_df, 'date', 'sales')
tr_a, va_a = agg_series.split_before(0.8)
print('Training aggregate-only NBEATS baseline (longer)...')
early_cb_b = EarlyStopping(monitor='val_loss', patience=20, mode='min', verbose=True)
ckpt_cb_b = ModelCheckpoint(dirpath='checkpoints', filename='nbeats_agg_best', monitor='val_loss', save_top_k=1, mode='min')
trainer_b = pl.Trainer(callbacks=[early_cb_b, ckpt_cb_b], enable_checkpointing=True, max_epochs=N_EPOCHS, logger=False, precision='64-true')
baseline = NBEATSModel(input_chunk_length=INPUT_CHUNK,
                       output_chunk_length=OUTPUT_CHUNK,
                       n_epochs=N_EPOCHS,
                       random_state=SEED)
# pass validation series to enable early stopping
baseline.fit(tr_a, val_series=va_a, val_past_covariates=None, trainer=trainer_b)

pred_a = baseline.predict(n=len(va_a), series=tr_a)
actual_a = va_a.to_series()
pred_a_s = pred_a.to_series()
common = actual_a.index.intersection(pred_a_s.index)
actual_a = actual_a.loc[common]
pred_a_s = pred_a_s.loc[common]
mae_base = mean_absolute_error(actual_a.values, pred_a_s.values)
mse = mean_squared_error(actual_a.values, pred_a_s.values)
rmse_base = float(np.sqrt(mse))
print(f'Baseline MAE: {mae_base:.2f}, RMSE: {rmse_base:.2f}')

if mean_actual <= 0:
    acc_base = 0.0
else:
    acc_base = max(0.0, 1.0 - (mae_base / mean_actual)) * 100.0
improvement_pct = 0.0
if mae_base > 0:
    improvement_pct = (mae_base - mae_global) / mae_base * 100.0
print(f'Baseline approximate accuracy: {acc_base:.2f}%')
print(f'Mean absolute improvement vs baseline: {improvement_pct:.2f}%')

# Save plots
plt.figure(figsize=(12,6))
train_agg = agg_series.split_before(0.8)[0]
train_agg.plot(label='Training Sales')
va_a.plot(label='Actual (Validation)')
# global aggregated forecast -> create TimeSeries from agg_pred
pred_df = pd.DataFrame({'date': agg_pred.index, 'sales': agg_pred.values})
pred_ts = TimeSeries.from_dataframe(pred_df, 'date', 'sales')
pred_ts.plot(label='Global+Static Forecast', color='blue')
# baseline forecast
pred_a.plot(label='Aggregate Baseline Forecast', color='green')
plt.axvline(train_agg.end_time(), color='red', linestyle='--', label='Train/Forecast Split')
plt.title('Integrated Global NBEATS (with static features) vs Baseline')
plt.legend()
plt.tight_layout()
all_index = pd.concat([train_agg.to_series(), va_a.to_series()]).index
plt.gca().set_xticks(all_index[::max(1, len(all_index)//10)])
plt.gca().set_xticklabels([dt.strftime('%d-%m') for dt in all_index[::max(1, len(all_index)//10)]], rotation=45)
plt.savefig('integrated_with_static_vs_baseline.png', dpi=200)
plt.close()

# Re-open the forecast plot area to draw annotations (or create a small summary image)
fig, ax = plt.subplots(figsize=(12,6))
train_agg.plot(label='Training Sales', ax=ax)
va_a.plot(label='Actual (Validation)', ax=ax)
pred_ts.plot(label='Global+Static Forecast', color='blue', ax=ax)
pred_a.plot(label='Aggregate Baseline Forecast', color='green', ax=ax)
ax.axvline(train_agg.end_time(), color='red', linestyle='--', label='Train/Forecast Split')
ax.set_title('Integrated Global NBEATS (with static features) vs Baseline')
ax.legend()
txt = f"Global MAE: {mae_global:.0f}\nGlobal RMSE: {rmse_global:.0f}\nGlobal Acc: {acc_global:.2f}%\n\nBaseline MAE: {mae_base:.0f}\nBaseline RMSE: {rmse_base:.0f}\nBaseline Acc: {acc_base:.2f}%\n\nImprovement: {improvement_pct:.2f}%"
ax.text(0.02, 0.95, txt, transform=ax.transAxes, fontsize=10, va='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
plt.tight_layout()
plt.savefig('integrated_with_static_vs_baseline_annotated.png', dpi=200)
plt.close()

metrics = pd.DataFrame({'Global+Static':[mae_global, rmse_global], 'Aggregate_Baseline':[mae_base, rmse_base]}, index=['MAE','RMSE'])
ax = metrics.plot.bar(figsize=(8,5), rot=0)
plt.title('Errors: Global+Static vs Aggregate Baseline (Lower better)')
plt.ylabel('Error')
plt.tight_layout()
plt.savefig('metrics_global_static_vs_baseline.png', dpi=200)
plt.close()

# Annotate metrics with accuracy numbers and improvement
fig, ax = plt.subplots(figsize=(8,5))
metrics.plot.bar(ax=ax, rot=0)
ax.set_title('Errors: Global+Static vs Aggregate Baseline (Lower better)')
for i, col in enumerate(metrics.columns):
    # annotate MAE value and corresponding accuracy
    mae_val = metrics.loc['MAE', col]
    rmse_val = metrics.loc['RMSE', col]
    acc = acc_global if col == 'Global+Static' else acc_base
    ax.text(i - 0.15, mae_val + (metrics.values.max()*0.02), f"MAE: {mae_val:.0f}\nAcc: {acc:.2f}%", fontsize=9)
# add improvement text
ax.text(0.95, 0.95, f"Improvement vs baseline: {improvement_pct:.2f}%", transform=ax.transAxes, ha='right', va='top', fontsize=10, bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
plt.tight_layout()
plt.savefig('metrics_global_static_vs_baseline_annotated.png', dpi=200)
plt.close()

print('Saved plots: integrated_with_static_vs_baseline.png, metrics_global_static_vs_baseline.png')
print('Done')
