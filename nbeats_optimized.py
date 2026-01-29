import warnings
warnings.filterwarnings('ignore')

import os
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
N_EPOCHS = 200
ENSEMBLE_SIZE = 3
PATIENCE = 30

MIN_SERIES_LENGTH = INPUT_CHUNK + OUTPUT_CHUNK + 20

df = pd.read_csv('Integrated_Sales_Data.csv')
if 'date' not in df.columns:
    raise SystemExit("No 'date' column in Integrated_Sales_Data.csv")
df['date'] = pd.to_datetime(df['date'], errors='coerce')
df = df[df['date'].notna() & df['sales'].notna()].copy()

# Ensure feature columns
for col in ['price', 'markdown', 'product_category', 'promo_flag', 'holiday_flag', 'store_id']:
    if col not in df.columns:
        df[col] = 0

# Build per-store series and time-varying covariates (lags + rolling mean)
store_groups = df.groupby('store_id')
store_series = {}
store_covs = {}
store_static = {}
for store, g in store_groups:
    s = g.groupby('date')['sales'].sum().reset_index().sort_values('date')
    if len(s) >= MIN_SERIES_LENGTH:
        ts = TimeSeries.from_dataframe(s, 'date', 'sales')
        # compute lags and rolling mean
        s = s.set_index('date')
        s['lag_1'] = s['sales'].shift(1)
        s['lag_7'] = s['sales'].shift(7)
        s['roll_7'] = s['sales'].rolling(7, min_periods=1).mean()
        s = s.fillna(method='ffill').fillna(0)
        cov_df = s[['lag_1', 'lag_7', 'roll_7']].reset_index().rename(columns={'index':'date'})
        cov_ts = TimeSeries.from_dataframe(cov_df, time_col='date', value_cols=['lag_1','lag_7','roll_7'])
        store_series[store] = ts
        store_covs[store] = cov_ts
        # static features
        feat = {}
        feat['avg_price'] = float(g['price'].replace('Unknown', 0).astype(float).mean()) if 'price' in g.columns else 0.0
        feat['avg_markdown'] = float(g['markdown'].astype(float).mean()) if 'markdown' in g.columns else 0.0
        try:
            prod_vals = pd.to_numeric(g['product_category'], errors='coerce')
            feat['prod_mean'] = float(prod_vals.mean()) if not prod_vals.isna().all() else 0.0
        except Exception:
            feat['prod_mean'] = 0.0
        feat['promo_rate'] = float(g['promo_flag'].apply(lambda x: 0 if pd.isna(x) else (int(float(x)) if str(x).replace('.','',1).isdigit() else 0)).mean())
        feat['holiday_rate'] = float(g['holiday_flag'].apply(lambda x: 0 if pd.isna(x) else (int(float(x)) if str(x).replace('.','',1).isdigit() else 0)).mean())
        store_static[store] = feat

if not store_series:
    raise SystemExit('No store series with sufficient length found')

print(f'Using {len(store_series)} store series for optimized training')

# Prepare training/validation lists
stores = list(store_series.keys())
train_list = []
val_tuples = []
past_cov_list = []
val_past_cov_list = []
# scaler for covariates (fit on concatenated covariates)
all_covs = pd.concat([store_covs[s].to_dataframe().set_index(store_covs[s].time_index) for s in stores])
scaler = StandardScaler()
scaler.fit(all_covs)

for store in stores:
    ts = store_series[store]
    cov = store_covs[store]
    tr, va = ts.split_before(0.8)
    # scale covariates
    cov_df = cov.to_dataframe()
    cov_df[:] = scaler.transform(cov_df)
    cov_scaled = TimeSeries.from_dataframe(cov_df.reset_index().rename(columns={'index':'date'}), time_col='date', value_cols=cov_df.columns.tolist())
    # append static features as additional past covariates (repeat values across time)
    feats = store_static[store]
    idx = tr.time_index
    static_df = pd.DataFrame({k: np.repeat(v, len(idx)) for k, v in feats.items()}, index=idx).reset_index().rename(columns={'index':'date'})
    static_ts = TimeSeries.from_dataframe(static_df, time_col='date', value_cols=list(feats.keys()))
    # merge static + time-varying by aligning on index (use tr index for past_covariates)
    # create past_cov aligned with tr
    past_cov_df = cov_scaled.to_dataframe().reindex(tr.time_index).fillna(method='ffill').fillna(0)
    static_df2 = pd.DataFrame({k: np.repeat(v, len(past_cov_df)) for k, v in feats.items()}, index=past_cov_df.index)
    left = past_cov_df.reset_index().rename(columns={'index':'date'})
    right = static_df2.reset_index()
    right.columns = ['date'] + list(static_df2.columns)
    merged = pd.merge(left, right, on='date')
    value_cols = list(past_cov_df.columns) + list(feats.keys())
    past_cov_ts = TimeSeries.from_dataframe(merged, time_col='date', value_cols=value_cols)

    # validation past covariates aligned with va (use last observed cov values forward-filled + static)
    full_cov_df = cov_scaled.to_dataframe().reindex(pd.date_range(start=tr.start_time(), end=va.end_time(), freq=tr.time_index.freq)).fillna(method='ffill').fillna(0)
    static_df_full = pd.DataFrame({k: np.repeat(v, len(full_cov_df)) for k, v in feats.items()}, index=full_cov_df.index)
    leftf = full_cov_df.reset_index().rename(columns={'index':'date'})
    rightf = static_df_full.reset_index()
    rightf.columns = ['date'] + list(static_df_full.columns)
    merged_full = pd.merge(leftf, rightf, on='date')
    val_past_ts = TimeSeries.from_dataframe(merged_full, time_col='date', value_cols=value_cols)

    train_list.append(tr)
    past_cov_list.append(past_cov_ts)
    val_tuples.append((store, tr, va))
    val_past_cov_list.append(val_past_ts)

# Prepare aggregate actual series for evaluation later
agg_df = df.groupby('date')['sales'].sum().reset_index()
agg_series = TimeSeries.from_dataframe(agg_df, 'date', 'sales')
tr_a, va_a = agg_series.split_before(0.8)

def train_and_predict(seed):
    np.random.seed(seed)
    pl.seed_everything(seed)
    early = EarlyStopping(monitor='val_loss', patience=PATIENCE, mode='min', verbose=False)
    ckpt = ModelCheckpoint(dirpath=f'checkpoints/opt_{seed}', filename=f'nbeats_opt_{seed}', monitor='val_loss', save_top_k=1, mode='min')
    trainer = pl.Trainer(callbacks=[early, ckpt], enable_checkpointing=True, max_epochs=N_EPOCHS, logger=False, precision='64-true')
    model = NBEATSModel(input_chunk_length=INPUT_CHUNK,
                       output_chunk_length=OUTPUT_CHUNK,
                       n_epochs=N_EPOCHS,
                       random_state=seed,
                       num_stacks=4,
                       num_blocks=3,
                       layer_widths=512)
    # Use val series and val_past_covariates
    model.fit(train_list, past_covariates=past_cov_list, val_series=[v for (_s, _tr, v) in val_tuples], val_past_covariates=val_past_cov_list, trainer=trainer)

    # Forecast per-store and aggregate
    agg_actual = None
    agg_pred = None
    for store, tr, va in val_tuples:
        n = len(va)
        feats = store_static[store]
        # prepare past_cov for prediction: use merged_full range from tr start to tr+ n
        idx = tr.time_index
        freq = tr.time_index.freq
        if freq is None:
            freq = pd.infer_freq(tr.time_index)
        if freq is None:
            diffs = np.diff(tr.time_index.values).astype('timedelta64[s]').astype(int)
            sec = int(np.median(diffs))
            freq = f"{sec}S"
        full_index = pd.date_range(start=tr.start_time(), periods=len(tr)+n, freq=freq)
        # attempt to build cov from store_covs scaled last-values
        cov_full = store_covs[store].to_dataframe().reindex(full_index).fillna(method='ffill').fillna(0)
        cov_full[:] = scaler.transform(cov_full)
        static_full = pd.DataFrame({k: np.repeat(v, len(full_index)) for k, v in feats.items()}, index=full_index)
        leftf = cov_full.reset_index().rename(columns={'index':'date'})
        rightf = static_full.reset_index()
        rightf.columns = ['date'] + list(static_full.columns)
        merged_full = pd.merge(leftf, rightf, on='date')
        # ensure unique columns
        merged_full = merged_full.loc[:, ~merged_full.columns.duplicated()]
        value_cols_full = [c for c in merged_full.columns if c != 'date']
        past_full_ts = TimeSeries.from_dataframe(merged_full, time_col='date', value_cols=value_cols_full)
        pred_ts = model.predict(n=n, series=tr, past_covariates=past_full_ts)
        actual = va.to_series()
        pred = pred_ts.to_series()
        common = actual.index.intersection(pred.index)
        a = actual.loc[common]
        p = pred.loc[common]
        if agg_actual is None:
            agg_actual = a.copy()
            agg_pred = p.copy()
        else:
            agg_actual = agg_actual.reindex(agg_actual.index.union(a.index)).fillna(0) + a.reindex(agg_actual.index.union(a.index)).fillna(0)
            agg_pred = agg_pred.reindex(agg_pred.index.union(p.index)).fillna(0) + p.reindex(agg_pred.index.union(p.index)).fillna(0)
    # align
    idx = agg_actual.index.intersection(agg_pred.index)
    agg_actual = agg_actual.loc[idx]
    agg_pred = agg_pred.loc[idx]
    mae = mean_absolute_error(agg_actual.values, agg_pred.values)
    rmse = float(np.sqrt(mean_squared_error(agg_actual.values, agg_pred.values)))
    return mae, rmse, agg_actual, agg_pred

results = []
preds = []
for i in range(ENSEMBLE_SIZE):
    seed = SEED + i * 7
    print(f'Training ensemble member {i+1}/{ENSEMBLE_SIZE} with seed {seed}...')
    mae, rmse, a, p = train_and_predict(seed)
    results.append((mae, rmse))
    preds.append((a, p))
    print(f'  member {i+1} MAE: {mae:.2f}, RMSE: {rmse:.2f}')

# average ensemble predictions (align indexes)
agg_actual = preds[0][0]
all_pred_index = agg_actual.index
ensemble_sum = np.zeros(len(agg_actual))
for a, p in preds:
    p_re = p.reindex(all_pred_index).fillna(0)
    ensemble_sum += p_re.values
ensemble_avg = ensemble_sum / ENSEMBLE_SIZE

mae_ens = mean_absolute_error(agg_actual.values, ensemble_avg)
rmse_ens = float(np.sqrt(mean_squared_error(agg_actual.values, ensemble_avg)))

mean_actual = float(np.mean(agg_actual.values)) if len(agg_actual) > 0 else 0.0
acc_ens = max(0.0, 1.0 - (mae_ens / mean_actual)) * 100.0 if mean_actual > 0 else 0.0

print(f'Ensemble MAE: {mae_ens:.2f}, RMSE: {rmse_ens:.2f}, Approx Acc: {acc_ens:.2f}%')

# Save plots
os.makedirs('plots', exist_ok=True)
fig, ax = plt.subplots(figsize=(12,6))
train_agg = agg_series.split_before(0.8)[0]
train_agg.plot(label='Training Sales', ax=ax)
va_a.plot(label='Actual (Validation)', ax=ax)
pd.Series(ensemble_avg, index=agg_actual.index).plot(label='Ensemble Forecast', color='blue', ax=ax)
ax.axvline(train_agg.end_time(), color='red', linestyle='--', label='Train/Forecast Split')
ax.set_title('Optimized Ensemble NBEATS Forecast (Global + lags + static)')
ax.legend()
txt = f"Ensemble MAE: {mae_ens:.0f}\nEnsemble RMSE: {rmse_ens:.0f}\nEnsemble Acc: {acc_ens:.2f}%"
ax.text(0.02, 0.95, txt, transform=ax.transAxes, fontsize=10, va='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
plt.tight_layout()
plt.savefig('plots/optimized_ensemble_forecast_annotated.png', dpi=200)
plt.close()

metrics = pd.DataFrame({'Ensemble':[mae_ens, rmse_ens]}, index=['MAE','RMSE'])
ax = metrics.plot.bar(figsize=(6,4), rot=0)
ax.set_title('Optimized Ensemble Errors')
for i, val in enumerate(metrics['Ensemble'].values):
    ax.text(i - 0.15, val + (metrics.values.max()*0.02), f"{val:.0f}", fontsize=9)
plt.tight_layout()
plt.savefig('plots/optimized_ensemble_metrics_annotated.png', dpi=200)
plt.close()

print('Saved plots in plots/ folder: optimized_ensemble_forecast_annotated.png, optimized_ensemble_metrics_annotated.png')

# Train aggregate-only baseline with early stopping for fair comparison
print('Training aggregate-only NBEATS baseline for comparison...')
early_b = EarlyStopping(monitor='val_loss', patience=PATIENCE, mode='min', verbose=False)
ckpt_b = ModelCheckpoint(dirpath='checkpoints/agg_compare', filename='nbeats_agg_compare', monitor='val_loss', save_top_k=1, mode='min')
trainer_b = pl.Trainer(callbacks=[early_b, ckpt_b], enable_checkpointing=True, max_epochs=N_EPOCHS, logger=False, precision='64-true')
baseline = NBEATSModel(input_chunk_length=INPUT_CHUNK, output_chunk_length=OUTPUT_CHUNK, n_epochs=N_EPOCHS, random_state=SEED)
# fit on aggregate series with validation
baseline.fit(tr_a, val_series=va_a, trainer=trainer_b)
pred_a = baseline.predict(n=len(va_a), series=tr_a)
pred_a_s = pred_a.to_series()
common = agg_actual.index.intersection(pred_a_s.index)
pred_a_aligned = pred_a_s.reindex(common).fillna(0)
actual_aligned = agg_actual.reindex(common).fillna(0)
mae_base = mean_absolute_error(actual_aligned.values, pred_a_aligned.values)
rmse_base = float(np.sqrt(mean_squared_error(actual_aligned.values, pred_a_aligned.values)))
acc_base = max(0.0, 1.0 - (mae_base / mean_actual)) * 100.0 if mean_actual > 0 else 0.0
print(f'Baseline MAE: {mae_base:.2f}, RMSE: {rmse_base:.2f}, Approx Acc: {acc_base:.2f}%')

# Save comparison forecast plot
fig, ax = plt.subplots(figsize=(12,6))
train_agg.plot(label='Training Sales', ax=ax)
va_a.plot(label='Actual (Validation)', ax=ax)
pd.Series(ensemble_avg, index=agg_actual.index).plot(label='Ensemble Forecast', color='blue', ax=ax)
pred_a_aligned.plot(label='Aggregate Baseline Forecast', color='green', ax=ax)
ax.axvline(train_agg.end_time(), color='red', linestyle='--', label='Train/Forecast Split')
ax.set_title('Optimized Ensemble vs Aggregate Baseline')
ax.legend()
txt = f"Ensemble MAE: {mae_ens:.0f}\nEnsemble RMSE: {rmse_ens:.0f}\nEnsemble Acc: {acc_ens:.2f}%\n\nBaseline MAE: {mae_base:.0f}\nBaseline RMSE: {rmse_base:.0f}\nBaseline Acc: {acc_base:.2f}%\n\nImprovement: {(mae_base-mae_ens)/mae_base*100.0:.2f}%"
ax.text(0.02, 0.95, txt, transform=ax.transAxes, fontsize=10, va='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
plt.tight_layout()
plt.savefig('plots/optimized_vs_baseline_forecast_annotated.png', dpi=200)
plt.close()

# Save comparison metrics plot
metrics_cmp = pd.DataFrame({'Ensemble':[mae_ens, rmse_ens], 'Baseline':[mae_base, rmse_base]}, index=['MAE','RMSE'])
ax = metrics_cmp.plot.bar(figsize=(8,5), rot=0)
ax.set_title('Optimized Ensemble vs Baseline Errors')
ax.text(0.95, 0.95, f"Improvement vs baseline: {(mae_base-mae_ens)/mae_base*100.0:.2f}%", transform=ax.transAxes, ha='right', va='top', fontsize=10, bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
plt.tight_layout()
plt.savefig('plots/optimized_vs_baseline_metrics_annotated.png', dpi=200)
plt.close()

print('Saved comparison plots: plots/optimized_vs_baseline_forecast_annotated.png, plots/optimized_vs_baseline_metrics_annotated.png')
