# ============================================================
#  Car Price Predictor — Tanzania
#  Train Script
#  Author: Freddy Nyanda
# ============================================================
import pandas as pd
import numpy as np
import joblib
import os
import requests
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_absolute_error, r2_score
import lightgbm as lgb

# ── Paths ────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, 'data', 'car_price_prediction.csv')
MODEL_PATH = os.path.join(BASE_DIR, 'models', 'car_price_model.pkl')
ENCODER_PATH = os.path.join(BASE_DIR, 'models', 'label_encoders.pkl')
RATE_PATH = os.path.join(BASE_DIR, 'models', 'exchange_rate.pkl')

# ── Features ─────────────────────────────────────────────────
FEATURES = ['Manufacturer', 'Prod. year', 'Category',
            'Fuel type', 'Engine volume', 'Mileage',
            'Cylinders', 'Gear box type', 'Drive wheels',
            'Doors', 'Airbags', 'Levy']

CAT_COLS = ['Manufacturer', 'Category', 'Fuel type',
            'Gear box type', 'Drive wheels']

TARGET = 'Price'

def get_exchange_rate():
    """Fetch live USD to TZS rate"""
    try:
        r = requests.get('https://open.er-api.com/v6/latest/USD', timeout=5)
        rate = r.json()['rates']['TZS']
        print(f"✅ Live rate: 1 USD = {rate:,.0f} TZS")
        return rate
    except:
        print("⚠️ Using fallback rate: 2597 TZS")
        return 2597

def clean_data(df):
    """Clean raw dataset"""
    # Fix Levy
    df['Levy'] = df['Levy'].replace('-', '0')
    df['Levy'] = pd.to_numeric(df['Levy'], errors='coerce').fillna(0)

    # Fix Mileage
    df['Mileage'] = df['Mileage'].str.replace(' km', '').str.replace(',', '')
    df['Mileage'] = pd.to_numeric(df['Mileage'], errors='coerce')

    # Fix Engine volume
    df['Engine volume'] = df['Engine volume'].str.replace(' Turbo', '')
    df['Engine volume'] = pd.to_numeric(df['Engine volume'], errors='coerce')

    # Fix Doors
    doors_map = {'04-May': 4, '02-Mar': 2, '>5': 5}
    df['Doors'] = df['Doors'].map(doors_map)

    # Remove outliers
    Q1 = df[TARGET].quantile(0.05)
    Q3 = df[TARGET].quantile(0.95)
    df = df[(df[TARGET] >= Q1) & (df[TARGET] <= Q3)]

    # Drop nulls
    df = df.dropna(subset=[TARGET, 'Mileage', 'Engine volume'])

    print(f"✅ Cleaned data: {df.shape[0]} rows")
    return df

def train():
    print("=" * 50)
    print("  Car Price Predictor — Training Pipeline")
    print("=" * 50)

    # Load
    print("\n📂 Loading data...")
    df = pd.read_csv(DATA_PATH)
    print(f"✅ Loaded: {df.shape[0]} rows")

    # Clean
    print("\n🧹 Cleaning data...")
    df = clean_data(df)

    # Exchange rate
    print("\n💱 Fetching exchange rate...")
    rate = get_exchange_rate()
    joblib.dump(rate, RATE_PATH)

    # Encode
    print("\n🔧 Encoding features...")
    df_model = df[FEATURES + [TARGET]].copy()
    le_dict = {}
    for col in CAT_COLS:
        le_dict[col] = LabelEncoder()
        df_model[col] = le_dict[col].fit_transform(df_model[col].astype(str))

    # Split
    X = df_model[FEATURES]
    y = df_model[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Train
    print("\n🤖 Training LightGBM model...")
    model = lgb.LGBMRegressor(
        n_estimators=500,
        learning_rate=0.05,
        max_depth=8,
        num_leaves=31,
        random_state=42,
        verbose=-1
    )
    model.fit(X_train, y_train)

    # Evaluate
    y_pred = model.predict(X_test)
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    print(f"\n📊 Model Performance:")
    print(f"   R² Score:  {r2:.4f}")
    print(f"   MAE: ${mae:,.0f} USD")
    print(f"   MAE TZS: TSh {mae * rate:,.0f}")

    # Save
    print("\n💾 Saving model...")
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    joblib.dump(le_dict, ENCODER_PATH)

    print("\n✅ Training complete!")
    print(f"   Model: {MODEL_PATH}")
    return r2, mae

if __name__ == '__main__':
    train()