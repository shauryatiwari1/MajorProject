import pandas as pd
from darts import TimeSeries
from darts.models import NBEATSModel
from darts.utils.timeseries_generation import datetime_attribute_timeseries
import matplotlib.pyplot as plt

# Load integrated data
df = pd.read_csv("Integrated_Sales_Data.csv")


# export ADBREW_CODEBASE_PATH="$(pwd)/src"


# Use Walmart data with valid date
df_walmart = df[(df["source"] == "Walmart") & (df["date"].notnull())].copy()
df_walmart["date"] = pd.to_datetime(df_walmart["date"], errors="coerce")
df_walmart = df_walmart.sort_values(["store_id", "date"])

# Aggregate sales by date (for univariate forecasting)
df_agg = df_walmart.groupby("date")["sales"].sum().reset_index()

# Create Darts TimeSeries object
ts = TimeSeries.from_dataframe(df_agg, time_col="date", value_cols="sales")

# Split into train/val
train, val = ts.split_before(0.8)

# Create and train NBEATS model
model = NBEATSModel(input_chunk_length=24, output_chunk_length=6, n_epochs=10, random_state=42)
model.fit(train, verbose=True)

# Forecast
forecast = model.predict(n=6)

# Plot results
plt.figure(figsize=(10,6))
train.plot(label="Training Sales")
forecast.plot(label="Forecast", color="blue")
plt.axvline(train.end_time(), color="red", linestyle="--", label="Train/Forecast Split")
plt.title("NBEATS Forecast (Walmart Aggregate Sales)")
plt.legend()
plt.tight_layout()
# Remove year from x-axis labels
plt.gca().set_xticklabels([dt.strftime('%d-%m') for dt in ts.time_index], rotation=45)
plt.savefig("darts_nbeats_forecast.png", dpi=200)
plt.show()

print("✅ Darts NBEATS model training and forecasting complete! Plot saved as darts_nbeats_forecast.png")
