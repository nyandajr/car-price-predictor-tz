name: 🚗 Car Price Predictor CI/CD

on:
  push:
    branches: [main, master]
  pull_request:
    branches: [main, master]

jobs:
  test:
    name: 🧪 Run Tests
    runs-on: ubuntu-latest

    steps:
    - name: 📥 Checkout code
      uses: actions/checkout@v3

    - name: 🐍 Set up Python
      uses: actions/setup-python@v4
      with:
        python-version: '3.11'

    - name: 📦 Install dependencies
      run: |
        pip install pandas numpy scikit-learn lightgbm \
                    fastapi uvicorn requests joblib pytest

    - name: 🤖 Train model
      run: python src/train.py

    - name: 🧪 Run tests
      run: python tests/test_model.py

    - name: ✅ Test API startup
      run: |
        python -m uvicorn src.app:app --host 0.0.0.0 --port 8000 &
        sleep 5
        curl http://localhost:8000/health