import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import FunctionTransformer, StandardScaler

def ratio_of_columns(x):
    return x[:, [0]] / x[:, [1]]

def ratio_of_columns_names(function_transformer, feature_names_in):
    return ["ratio"]