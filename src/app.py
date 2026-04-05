# ============================================================
#  Car Price Predictor — Tanzania
#  FastAPI Application
#  Author: Freddy Nyanda
# ============================================================
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from src.predict import predict 
app = FastAPI(
    title="🚗 Car Price Predictor — Tanzania",
    description="Predict used car prices in Tanzania Shillings using ML",
    version="1.0.0"
)

# ── Request Model ─────────────────────────────────────────────
class CarInput(BaseModel):
    manufacturer: str
    prod_year: int
    category: str
    fuel_type: str
    engine_volume: float
    mileage: int
    cylinders: int
    gear_box: str
    drive_wheels: str
    doors: int
    airbags: int
    levy: float = 0

# ── Routes ────────────────────────────────────────────────────
@app.get("/")
def home():
    return {
        "message": "🚗 Car Price Predictor — Tanzania",
        "version": "1.0.0",
        "author": "Freddy Nyanda",
        "endpoints": {
            "predict": "/predict",
            "health": "/health",
            "docs": "/docs"
        }
    }

@app.get("/health")
def health():
    return {"status": "✅ healthy"}

@app.post("/predict")
def predict_price(car: CarInput):
    try:
        result = predict(
            manufacturer=car.manufacturer,
            prod_year=car.prod_year,
            category=car.category,
            fuel_type=car.fuel_type,
            engine_volume=car.engine_volume,
            mileage=car.mileage,
            cylinders=car.cylinders,
            gear_box=car.gear_box,
            drive_wheels=car.drive_wheels,
            doors=car.doors,
            airbags=car.airbags,
            levy=car.levy
        )
        return {
            "status": "success",
            "input": car.model_dump(),
            "prediction": result
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/manufacturers")
def get_manufacturers():
    manufacturers = [
        "TOYOTA", "HONDA", "HYUNDAI", "FORD", "BMW",
        "MERCEDES-BENZ", "LEXUS", "CHEVROLET", "NISSAN",
        "MAZDA", "MITSUBISHI", "KIA", "VOLKSWAGEN", "AUDI"
    ]
    return {"manufacturers": manufacturers}

if __name__ == "__main__":
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)