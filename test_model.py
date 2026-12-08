import joblib
import pandas as pd
import transformers  # لازم است تا ratio_of_columns قابل پیدا شدن باشد

model = joblib.load("housing_model.pkl")

sample = pd.DataFrame([{
    "housing_median_age": 41.0,
    "total_rooms": 880.0,
    "total_bedrooms": 129.0,
    "population": 322.0,
    "households": 126.0,
    "median_income": 8.3252,
    "ocean_proximity": "NEAR BAY",
}])

print(model.predict(sample))