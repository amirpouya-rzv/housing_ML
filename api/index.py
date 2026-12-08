from pathlib import Path
from typing import Literal, Optional

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

import transformers  # noqa: F401  (لازم است تا ratio_of_columns قابل پیدا شدن باشد)

MODEL_PATH = Path(__file__).parent / "housing_model.pkl"
model = joblib.load(MODEL_PATH)

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],  # آدرس Vite
    allow_methods=["*"],
    allow_headers=["*"],
)


class HousingInput(BaseModel):
    housing_median_age: float
    total_rooms: float
    total_bedrooms: Optional[float] = None
    population: float
    households: float
    median_income: float
    ocean_proximity: Literal["<1H OCEAN", "INLAND", "NEAR OCEAN", "NEAR BAY", "ISLAND"]


@app.post("/api/predict")
def predict(data: HousingInput):
    row = data.model_dump()
    if row["total_bedrooms"] is None:
        row["total_bedrooms"] = np.nan

    df = pd.DataFrame([row])
    price = model.predict(df)[0]
    return {"predicted_median_house_value": float(price)}