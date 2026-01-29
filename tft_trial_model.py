import pandas as pd
import torch
import torch.nn as nn
import pytorch_lightning as pl
from pytorch_lightning import Trainer
import numpy as np
from torch.utils.data import DataLoader, Dataset
import warnings
warnings.filterwarnings("ignore")

# Simple TFT-like model for testing
class SimpleTFTModel(pl.LightningModule):
    def __init__(self, input_size, hidden_size=32, num_layers=2, learning_rate=0.01):
        super().__init__()
        self.learning_rate = learning_rate
        self.save_hyperparameters()
        
        # Simple LSTM-based architecture
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=0.1
        )
        
        self.output_layer = nn.Linear(hidden_size, 1)
        self.loss_fn = nn.MSELoss()
        
    def forward(self, x):
        # x shape: (batch_size, seq_len, features)
        lstm_out, _ = self.lstm(x)
        # Take the last output for prediction
        output = self.output_layer(lstm_out[:, -1, :])
        return output
    
    def training_step(self, batch, batch_idx):
        x, y = batch
        y_hat = self(x)
        loss = self.loss_fn(y_hat.squeeze(), y.squeeze())
        self.log('train_loss', loss, prog_bar=True)
        return loss
    
    def validation_step(self, batch, batch_idx):
        x, y = batch
        y_hat = self(x)
        loss = self.loss_fn(y_hat.squeeze(), y.squeeze())
        self.log('val_loss', loss, prog_bar=True)
        return loss
    
    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters(), lr=self.learning_rate)

# Custom Dataset for time series
class TimeSeriesDataset(Dataset):
    def __init__(self, data, seq_length, target_col='sales', feature_cols=None):
        self.data = data.copy()
        self.seq_length = seq_length
        self.target_col = target_col
        
        if feature_cols is None:
            self.feature_cols = [target_col]
        else:
            self.feature_cols = feature_cols
            
        # Normalize features
        self.feature_means = self.data[self.feature_cols].mean()
        self.feature_stds = self.data[self.feature_cols].std()
        self.data[self.feature_cols] = (self.data[self.feature_cols] - self.feature_means) / (self.feature_stds + 1e-8)
        
        self.sequences = self._create_sequences()
        
    def _create_sequences(self):
        sequences = []
        
        for store_id in self.data['store_id'].unique():
            store_data = self.data[self.data['store_id'] == store_id].sort_values('time_idx')
            
            # Create sequences for this store
            for i in range(len(store_data) - self.seq_length):
                # Input sequence
                x_data = store_data[self.feature_cols].iloc[i:i+self.seq_length].values
                # Target (next value)
                y_data = store_data[self.target_col].iloc[i+self.seq_length]
                
                sequences.append((x_data, y_data))
        
        return sequences
    
    def __len__(self):
        return len(self.sequences)
    
    def __getitem__(self, idx):
        x, y = self.sequences[idx]
        return torch.FloatTensor(x), torch.FloatTensor([y])

# Load and prepare data
print("Loading data...")
df = pd.read_csv("Integrated_Sales_Data.csv")

# Filter for Walmart data with valid dates
df_walmart = df[(df["source"] == "Walmart") & (df["date"].notnull())].copy()
df_walmart["date"] = pd.to_datetime(df_walmart["date"], errors="coerce")
df_walmart = df_walmart.dropna(subset=["date", "sales"])
df_walmart = df_walmart.sort_values(["store_id", "date"])

# Create time index
df_walmart["time_idx"] = df_walmart.groupby("store_id").cumcount() + 1

print(f"Data shape: {df_walmart.shape}")
print(f"Unique stores: {df_walmart['store_id'].nunique()}")
print(f"Date range: {df_walmart['date'].min()} to {df_walmart['date'].max()}")
print(f"Sales range: {df_walmart['sales'].min():.2f} to {df_walmart['sales'].max():.2f}")

# Check for sufficient data
if len(df_walmart) < 100:
    raise ValueError("Not enough data for training")

# Parameters
seq_length = 20  # Look back 20 time steps
test_split = 0.8

# Split data
split_point = int(len(df_walmart) * test_split)
train_data = df_walmart.iloc[:split_point]
val_data = df_walmart.iloc[split_point:]

print(f"Train data: {len(train_data)} samples")
print(f"Validation data: {len(val_data)} samples")

# Create datasets
feature_cols = ['sales']  # Start with just sales, can add more features later

train_dataset = TimeSeriesDataset(train_data, seq_length, 'sales', feature_cols)
val_dataset = TimeSeriesDataset(val_data, seq_length, 'sales', feature_cols)

print(f"Training sequences: {len(train_dataset)}")
print(f"Validation sequences: {len(val_dataset)}")

if len(train_dataset) == 0:
    raise ValueError("No training sequences created")

# Create dataloaders
train_dataloader = DataLoader(train_dataset, batch_size=32, shuffle=True, num_workers=0)
val_dataloader = DataLoader(val_dataset, batch_size=32, shuffle=False, num_workers=0) if len(val_dataset) > 0 else None

# Test data loading
print("Testing data loading...")
try:
    train_batch = next(iter(train_dataloader))
    x_batch, y_batch = train_batch
    print(f"✓ Training batch shapes: X={x_batch.shape}, Y={y_batch.shape}")
except Exception as e:
    print(f"✗ Training data loading failed: {e}")
    raise

if val_dataloader:
    try:
        val_batch = next(iter(val_dataloader))
        x_val, y_val = val_batch
        print(f"✓ Validation batch shapes: X={x_val.shape}, Y={y_val.shape}")
    except Exception as e:
        print(f"⚠ Validation data loading failed: {e}")
        val_dataloader = None

# Create model
input_size = len(feature_cols)
model = SimpleTFTModel(
    input_size=input_size,
    hidden_size=32,
    num_layers=2,
    learning_rate=0.001
)

print(f"Model input size: {input_size}")
print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

# Train model
print("Starting training...")
trainer = Trainer(
    max_epochs=3,  # More epochs since it's a simple model
    accelerator="cpu",
    devices=1,
    enable_checkpointing=False,
    logger=False,
    enable_progress_bar=True,
    log_every_n_steps=50,
)

try:
    if val_dataloader:
        trainer.fit(model, train_dataloader, val_dataloader)
    else:
        trainer.fit(model, train_dataloader)
    print("✅ Model training complete!")
    
    # Simple prediction test
    model.eval()
    with torch.no_grad():
        test_x, test_y = next(iter(train_dataloader))
        pred = model(test_x[:5])  # Predict on first 5 samples
        print(f"\nSample predictions:")
        print(f"Actual:    {test_y[:5].squeeze().numpy()}")
        print(f"Predicted: {pred.squeeze().numpy()}")
        
except Exception as e:
    print(f"Training failed: {e}")
    import traceback
    traceback.print_exc()
    
    # Try minimal training
    print("Trying minimal training...")
    trainer = Trainer(
        max_epochs=1,
        fast_dev_run=5,
        accelerator="cpu",
        devices=1,
        enable_checkpointing=False,
        logger=False,
    )
    trainer.fit(model, train_dataloader)
    print("✅ Minimal training complete!")

    