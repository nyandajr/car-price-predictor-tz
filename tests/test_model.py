# ============================================================
#  Car Price Predictor — Tanzania
#  Automated Tests
#  Author: Freddy Nyanda
# ============================================================
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from predict import predict
import pytest

def test_toyota_prediction():
    """Toyota should return a valid price"""
    result = predict("TOYOTA", 2015, "Sedan", "Petrol",
                    2.5, 150000, 4, "Automatic", "Front", 4, 8)
    assert result['price_usd'] > 0
    assert result['price_tzs'] > 0
    print(f"✅ Toyota: {result['price_tzs_formatted']}")

def test_bmw_prediction():
    """BMW should be more expensive than Honda"""
    bmw = predict("BMW", 2016, "Sedan", "Petrol",
                 2.0, 120000, 4, "Automatic", "Rear", 4, 8)
    honda = predict("HONDA", 2016, "Hatchback", "Petrol",
                   1.5, 120000, 4, "Automatic", "Front", 4, 4)
    assert bmw['price_usd'] > honda['price_usd']
    print(f"✅ BMW ({bmw['price_tzs_formatted']}) > Honda ({honda['price_tzs_formatted']})")

def test_newer_car_more_expensive():
    """Newer car should cost more than older same model"""
    new_car = predict("TOYOTA", 2020, "Sedan", "Petrol",
                     2.5, 50000, 4, "Automatic", "Front", 4, 8)
    old_car = predict("TOYOTA", 2010, "Sedan", "Petrol",
                     2.5, 200000, 4, "Automatic", "Front", 4, 8)
    assert new_car['price_usd'] > old_car['price_usd']
    print(f"✅ 2020 ({new_car['price_tzs_formatted']}) > 2010 ({old_car['price_tzs_formatted']})")

def test_exchange_rate():
    """Exchange rate should be realistic"""
    result = predict("TOYOTA", 2015, "Sedan", "Petrol",
                    2.5, 150000, 4, "Automatic", "Front", 4, 8)
    assert 2000 < result['exchange_rate'] < 4000
    print(f"✅ Exchange rate: {result['exchange_rate']:,.0f} TZS/USD")

def test_unknown_manufacturer():
    """Unknown manufacturer should not crash"""
    result = predict("UNKNOWN_BRAND", 2015, "Sedan", "Petrol",
                    2.5, 150000, 4, "Automatic", "Front", 4, 8)
    assert result['price_usd'] > 0
    print(f"✅ Unknown brand handled: {result['price_tzs_formatted']}")

if __name__ == '__main__':
    print("=" * 50)
    print("  Running Car Price Predictor Tests")
    print("=" * 50)
    test_toyota_prediction()
    test_bmw_prediction()
    test_newer_car_more_expensive()
    test_exchange_rate()
    test_unknown_manufacturer()
    print("\n✅ All tests passed!")