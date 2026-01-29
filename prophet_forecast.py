import pandas as pd
from prophet import Prophet
import matplotlib.pyplot as plt

# Load integrated data
df = pd.read_csv("Integrated_Sales_Data.csv")

# Use Walmart data with valid date
df_walmart = df[(df["source"] == "Walmart") & (df["date"].notnull())].copy()
df_walmart["date"] = pd.to_datetime(df_walmart["date"], errors="coerce")
df_walmart = df_walmart.sort_values(["date"])

# Aggregate sales by date (for univariate forecasting)
df_agg = df_walmart.groupby("date")["sales"].sum().reset_index()

# Prepare data for Prophet
df_agg = df_agg.rename(columns={"date": "ds", "sales": "y"})

# Fit Prophet model
model = Prophet()
model.fit(df_agg)

# Make future dataframe and forecast
future = model.make_future_dataframe(periods=12)
forecast = model.predict(future)

# Split train and forecast
train_end = df_agg["ds"].max()
train_mask = forecast["ds"] <= train_end
forecast_mask = forecast["ds"] > train_end

# Plot results
plt.figure(figsize=(10,6))
plt.plot(forecast.loc[train_mask, "ds"], forecast.loc[train_mask, "yhat"], label="Training Sales")
plt.plot(forecast.loc[forecast_mask, "ds"], forecast.loc[forecast_mask, "yhat"], label="Forecast", color="blue")
plt.axvline(train_end, color="red", linestyle="--", label="Train/Forecast Split")
plt.title("Prophet Forecast (Walmart Aggregate Sales)")
plt.xlabel("Date")
plt.ylabel("Sales")
plt.tight_layout()
plt.gca().set_xticklabels([dt.strftime('%d-%m') for dt in forecast["ds"]], rotation=45)
plt.legend()
plt.savefig("prophet_forecast.png", dpi=200)
plt.show()

print("✅ Prophet model training and forecasting complete! Plot saved as prophet_forecast.png")
