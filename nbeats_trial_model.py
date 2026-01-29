import pandas as pd
import torch
from pytorch_lightning import Trainer
from pytorch_forecasting import TimeSeriesDataSet, NBeats, Baseline, QuantileLoss
from pytorch_forecasting.data import GroupNormalizer
from torch.utils.data import DataLoader

# Load integrated data
df = pd.read_csv("Integrated_Sales_Data.csv")

# Use all records with valid date (Walmart only, since BigMart has no date)
df_valid = df[df["date"].notnull()].copy()
df_valid["date"] = pd.to_datetime(df_valid["date"], errors="coerce")
df_valid = df_valid.sort_values(["store_id", "date"])

# Create time_idx (integer time index per store)
df_valid["time_idx"] = df_valid.groupby("store_id")["date"].rank(method="dense").astype(int)

# Only keep necessary columns for N-BEATS
required_cols = ["store_id", "time_idx", "sales"]
df_valid = df_valid[required_cols].reset_index(drop=True)
print("Columns in df_valid before dataset creation:", df_valid.columns.tolist())

# N-BEATS setup
max_encoder_length = 24  # history
max_prediction_length = 6  # forecast

# Define dataset for N-BEATS
training = TimeSeriesDataSet(
    df_valid,
    time_idx="time_idx",
    target="sales",
    group_ids=["store_id"],
    min_encoder_length=max_encoder_length,  # allow short sequences
    max_encoder_length=max_encoder_length,
    min_prediction_length=max_prediction_length,
    max_prediction_length=max_prediction_length,
    static_categoricals=[],
    static_reals=[],
    time_varying_known_categoricals=[],
    time_varying_known_reals=[],
    time_varying_unknown_categoricals=[],
    time_varying_unknown_reals=["sales"],
    target_normalizer=GroupNormalizer(groups=["store_id"], transformation="softplus"),
    add_relative_time_idx=False,
    add_target_scales=True,
    add_encoder_length=True,
    allow_missing_timesteps=True,
)

# Create dataloaders
train_dataloader = DataLoader(training, batch_size=64, shuffle=True)

# Create N-BEATS model
model = NBeats.from_dataset(
    training,
    learning_rate=0.03,
    weight_decay=1e-2,
    widths=[512, 512],
    backcast_loss_ratio=0.1,
    log_interval=10,
    reduce_on_plateau_patience=4,
)

# Train model (trial, 1 epoch)
trainer = Trainer(max_epochs=1, accelerator="cpu", devices=1)
trainer.fit(model, train_dataloader)

print("✅ Trial N-BEATS model training complete on all available time series data!")
