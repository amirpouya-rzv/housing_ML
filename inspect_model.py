import joblib

model = joblib.load("housing_model.pkl")
print(type(model).__name__)

def show(obj, indent=0):
    pad = "  " * indent
    if hasattr(obj, "steps"):
        for name, step in obj.steps:
            print(f"{pad}[{name}] {type(step).__name__}")
            show(step, indent + 1)
    elif hasattr(obj, "transformers"):
        for name, t, cols in obj.transformers:
            print(f"{pad}[{name}] {type(t).__name__} columns={cols}")
            show(t, indent + 1)
    else:
        for attr in ("n_nodes", "max_depth", "n_features_in_"):
            if hasattr(obj, attr):
                print(f"{pad}  {attr}={getattr(obj, attr)}")

show(model)
