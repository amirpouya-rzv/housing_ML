import json
from pathlib import Path

import joblib

OUT = Path.home() / "project" / "claifornia-housing-front" / "api" / "model.json"

model = joblib.load("housing_model.pkl")
ct = model.named_steps["transformation"]
tree_model = model.named_steps["dtr"]
t = tree_model.tree_

parts = {name: trans for name, trans, _ in ct.transformers_}


def scaled_block(name):
    pipe = parts[name]
    imp = pipe.named_steps["simpleimputer"]
    sc = pipe.named_steps["standardscaler"]
    return {
        "impute": [float(v) for v in imp.statistics_],
        "mean": [float(v) for v in sc.mean_],
        "scale": [float(v) for v in sc.scale_],
    }


rbf = parts["rbf"]

data = {
    "bedrooms": scaled_block("bedrooms"),
    "rooms_per_house": scaled_block("rooms_per_house"),
    "people_per_house": scaled_block("people_per_house"),
    "log": scaled_block("log"),
    "rbf": {
        "center": float(rbf.kw_args["Y"][0][0]),
        "gamma": float(rbf.kw_args["gamma"]),
    },
    "cat": {
        "categories": [
            str(c) for c in parts["cat"].named_steps["onehotencoder"].categories_[0]
        ],
    },
    "tree": {
        "children_left": [int(v) for v in t.children_left],
        "children_right": [int(v) for v in t.children_right],
        "feature": [int(v) for v in t.feature],
        "threshold": [float(v) for v in t.threshold],
        "value": [float(v) for v in t.value[:, 0, 0]],
    },
}

assert tree_model.n_features_in_ == 14
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(data), encoding="utf-8")
print("written:", OUT, OUT.stat().st_size, "bytes")