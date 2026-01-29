import pandas as pd
from huggingface_hub import hf_hub_download

try:
    from gluonts.torch.model.lag_llama import LagLlamaLightningModule
    from gluonts.dataset.pandas import PandasDataset
except ImportError:
    print("Lag-Llama not available. Install with: pip install gluonts[torch] transformers huggingface_hub")
    exit(1)

# Load your integrated sales data
df = pd.read_csv("Integrated_Sales_Data.csv")
df["date"] = pd.to_datetime(df["date"], errors="coerce")

# Filter for Walmart with valid dates
df_walmart = df[(df["source"] == "Walmart") & (df["date"].notnull())][["store_id", "date", "sales"]]

print("Setting up Lag-Llama...")

# Download pre-trained model
model_path = hf_hub_download(
    repo_id="time-series-foundation-models/Lag-Llama",
    filename="lag-llama.ckpt"
)

# Load model
model = LagLlamaLightningModule.load_from_checkpoint(model_path)
model.eval()

# Convert to GluonTS format
dataset = PandasDataset.from_long_dataframe(
    df_walmart,
    item_id="store_id",
    timestamp="date",
    target="sales"
)

# Make predictions
prediction_length = 12
forecasts = list(model.predict(dataset, prediction_length=prediction_length))

print("✅ Lag-Llama zero-shot forecasting complete!")
print(forecasts)
