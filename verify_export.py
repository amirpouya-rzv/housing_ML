import sys
from pathlib import Path

import joblib
import pandas as pd

sys.path.insert(0, str(Path.home() / "project" / "claifornia-housing-front" / "api"))
import index as light  # noqa: E402

model = joblib.load("housing_model.pkl")
cols = [
    "housing_median_age", "total_rooms", "total_bedrooms", "population",
    "households", "median_income", "ocean_proximity",
]
df = pd.read_csv("housing.csv").sample(300, random_state=0)
X = df[cols]
expected = model.predict(X)

worst = 0.0
for (_, row), exp in zip(X.iterrows(), expected):
    d = {}
    for c in cols:
        v = row[c]
        if c == "ocean_proximity":
            d[c] = v
        elif pd.isna(v):
            d[c] = None
        else:
            d[c] = float(v)
    worst = max(worst, abs(light.predict_price(d) - float(exp)))

print("rows:", len(X), "worst abs diff:", worst)