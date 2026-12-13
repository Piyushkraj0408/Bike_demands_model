
import joblib
import pandas as pd

from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI()

# Load trained model
model = joblib.load("bike_demand_model.pkl")


# Input validation
class BikeData(BaseModel):
    temperature: float
    humidity: float
    hour: int
    weekday: str
    holiday_flag: int


# Home endpoint
@app.get("/")
def home():
    return {
        "message": "Bike Demand Prediction API is running"
    }


# Prediction endpoint
@app.post("/predict")
def predict(data: BikeData):

    input_data = data.model_dump()

    df = pd.DataFrame([input_data])

    prediction = model.predict(df)

    return {
        "success": True,
        "prediction": str(prediction[0])
    }
