import joblib

model = joblib.load("housing_model.pkl")
ct = model.named_steps["transformation"]

for name, trans, cols in ct.transformers_:
    print("==", name, cols)
    steps = trans.steps if hasattr(trans, "steps") else [(name, trans)]
    for sname, step in steps:
        print("   ", sname, type(step).__name__)
        if hasattr(step, "func"):
            print("      func:", getattr(step.func, "__name__", step.func))
        if getattr(step, "kw_args", None):
            print("      kw_args:", step.kw_args)
        if hasattr(step, "strategy"):
            print("      strategy:", step.strategy)
        if hasattr(step, "statistics_"):
            print("      statistics_:", step.statistics_)
        if hasattr(step, "mean_"):
            print("      mean_:", step.mean_, "scale_:", step.scale_)
        if hasattr(step, "categories_"):
            print("      categories_:", step.categories_)

tree = model.named_steps["dtr"]
print("== tree")
print("   node_count:", tree.tree_.node_count)
print("   max_depth:", tree.max_depth)
