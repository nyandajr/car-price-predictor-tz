# ============================================================
#  Car Price Predictor — Tanzania
#  Prediction Script
#  Author: Freddy Nyanda
# ============================================================
import pandas as pd
import joblib
import os
import requests

# ── Paths ────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, 'models', 'car_price_model.pkl')
ENCODER_PATH = os.path.join(BASE_DIR, 'models', 'label_encoders.pkl')
RATE_PATH = os.path.join(BASE_DIR, 'models', 'exchange_rate.pkl')

FEATURES = ['Manufacturer', 'Prod. year', 'Category',
            'Fuel type', 'Engine volume', 'Mileage',
            'Cylinders', 'Gear box type', 'Drive wheels',
            'Doors', 'Airbags', 'Levy']

CAT_COLS = ['Manufacturer', 'Category', 'Fuel type',
            'Gear box type', 'Drive wheels']

def get_live_rate():
    try:
        r = requests.get('https://open.er-api.com/v6/latest/USD', timeout=5)
        return r.json()['rates']['TZS']
    except:
        return joblib.load(RATE_PATH)

def predict(manufacturer, prod_year, category, fuel_type,
            engine_volume, mileage, cylinders, gear_box,
            drive_wheels, doors, airbags, levy=0):
    
    # Load model and encoders
    model = joblib.load(MODEL_PATH)
    le_dict = joblib.load(ENCODER_PATH)
    rate = get_live_rate()

    # Build input
    input_data = pd.DataFrame([{
        'Manufacturer': manufacturer,
        'Prod. year': prod_year,
        'Category': category,
        'Fuel type': fuel_type,
        'Engine volume': engine_volume,
        'Mileage': mileage,
        'Cylinders': cylinders,
        'Gear box type': gear_box,
        'Drive wheels': drive_wheels,
        'Doors': doors,
        'Airbags': airbags,
        'Levy': levy
    }])

    # Encode categoricals
    for col in CAT_COLS:
        try:
            input_data[col] = le_dict[col].transform(
                input_data[col].astype(str)
            )
        except ValueError:
            input_data[col] = 0

    # Predict
    price_usd = model.predict(input_data[FEATURES])[0]
    price_tzs = price_usd * rate

    return {
        'price_usd': round(price_usd, 2),
        'price_tzs': round(price_tzs, 0),
        'price_tzs_formatted': f"TSh {price_tzs:,.0f}",
        'exchange_rate': rate
    }

if __name__ == '__main__':
    # Test predictions
    cars = [
        ("TOYOTA", 2015, "Sedan", "Petrol", 2.5, 150000, 4, "Automatic", "Front", 4, 8),
        ("TOYOTA", 2018, "Jeep", "Petrol", 2.7, 80000, 4, "Automatic", "4x4", 4, 6),
        ("BMW", 2016, "Sedan", "Petrol", 2.0, 120000, 4, "Automatic", "Rear", 4, 8),
        ("HONDA", 2014, "Hatchback", "Petrol", 1.5, 200000, 4, "Automatic", "Front", 4, 4),
    ]

    print("=" * 60)
    print("  Car Price Predictions — Tanzania Market")
    print("=" * 60)

    for car in cars:
        result = predict(*car)
        print(f"\n🚗 {car[0]} {car[2]} {car[1]} | {car[5]:,}km")
        print(f"   💵 USD: ${result['price_usd']:,.0f}")
        print(f"   🇹🇿 TZS: {result['price_tzs_formatted']}")