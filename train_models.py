import os
import pickle
import pandas as pd
from xgboost import XGBRegressor
from pathlib import Path


# Automatically finds the directory where train_models.py lives
BASE_DIR = Path(__file__).resolve().parent

# Routes cleanly to the processed csv file destination
DATA_PATH = BASE_DIR / "data" / "processed" / "TRAIN_PROCESSED.csv"

# Load the verified path location
df = pd.read_csv(DATA_PATH)

# Feature matrix EXCLUDES target leaks (#Order and Sales)
feature_cols = [
    'Store_Type', 'Location_Type', 'Region_Code',
    'Holiday', 'Discount', 'Month', 'DayOfWeek', 'IsWeekend'
]

X = df[feature_cols]
y_sales = df['Sales']
y_orders = df['#Order']  # Target #2

# Initialize Champions
sales_model = XGBRegressor(n_estimators=300, max_depth=6, random_state=42)
orders_model = XGBRegressor(n_estimators=300, max_depth=6, random_state=42)

print("Training Dual-Engine Prediction Pipeline...")
sales_model.fit(X, y_sales)
orders_model.fit(X, y_orders)

# Save both out professionally
os.makedirs('./models', exist_ok=True)
with open('./models/sales_xgb.pkl', 'wb') as f:
    pickle.dump(sales_model, f)
with open('./models/orders_xgb.pkl', 'wb') as f:
    pickle.dump(orders_model, f)

print("Success: Generated sales_xgb.pkl and orders_xgb.pkl")