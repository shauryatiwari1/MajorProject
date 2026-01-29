import pandas as pd
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer
from category_encoders import TargetEncoder

# 1. Load datasets
bigmart = pd.read_csv("bigmart.csv")
walmart = pd.read_csv("Walmart.csv")

# 2. Rename columns to unify schema
bigmart.rename(columns={
    "Item_Outlet_Sales": "sales",
    "Outlet_Identifier": "store_id",
    "Item_Type": "product_category",
    "Date": "date"
}, inplace=True)

walmart.rename(columns={
    "Weekly_Sales": "sales",
    "Store": "store_id",
    "Date": "date"
}, inplace=True)

# 3. Ensure 'date' format
if "date" in bigmart.columns:
    bigmart["date"] = pd.to_datetime(bigmart["date"], errors="coerce")
if "date" in walmart.columns:
    walmart["date"] = pd.to_datetime(walmart["date"], dayfirst=True, errors="coerce")

# 4. Define unified schema
numeric_cols = ["sales", "price", "markdown"]
cat_cols = ["product_category", "promo_flag", "holiday_flag"]

all_columns = ["date", "sales", "price", "markdown", "store_id",
               "product_category", "promo_flag", "holiday_flag"]

# Ensure both have all columns
for df in [bigmart, walmart]:
    for col in all_columns:
        if col not in df.columns:
            df[col] = None  # placeholder for missing columns

# 5. Fill missing categorical with "Unknown"
for df in [bigmart, walmart]:
    for col in cat_cols:
        df[col] = df[col].fillna("Unknown")

# 6. Impute missing numeric values safely
imputer = IterativeImputer()
for df in [bigmart, walmart]:
    valid_cols = [col for col in numeric_cols if df[col].notna().sum() > 0]
    missing_all = [col for col in numeric_cols if df[col].isna().all()]
    
    # Impute only partially-missing columns
    if valid_cols:
        df[valid_cols] = imputer.fit_transform(df[valid_cols])
    
    # Fill fully-missing columns with 0
    for col in missing_all:
        df[col] = 0

# 7. Reorder columns exactly same
bigmart = bigmart[all_columns]
walmart = walmart[all_columns]

# 8. Encode categorical features
encoder = TargetEncoder(cols=["product_category", "store_id"])
bigmart = encoder.fit_transform(bigmart, bigmart["sales"])
walmart = encoder.transform(walmart)

# 9. Add source label
bigmart["source"] = "BigMart"
walmart["source"] = "Walmart"

# 10. Combine datasets
combined_df = pd.concat([bigmart, walmart], ignore_index=True)

# 11. Save result
combined_df.to_csv("Integrated_Sales_Data.csv", index=False)

print("✅ Integration complete! Saved as 'Integrated_Sales_Data.csv'")
print(combined_df.head())
