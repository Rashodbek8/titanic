"""Data cleaning shared by training (train.py) and the web app (app.py)."""
import pandas as pd

# The 7 columns we use as input features
FEATURES = ["Pclass", "Gender", "Age", "SibSp", "Parch", "Fare", "Embarked"]


def fit_fill_values(df):
    """Learn the values used to fill missing data (from TRAINING data only)."""
    return {
        "Age": df["Age"].median(),                # Age: ~20% missing -> median
        "Fare": df["Fare"].median(),              # Fare: rarely missing -> median
        "Embarked": df["Embarked"].mode()[0],     # Embarked: 2 missing -> most common port
    }


def preprocess(df, fill_values):
    """Turn raw passenger rows into a numeric feature matrix X."""
    X = df[FEATURES].copy()

    # 1. Missing values
    for col, value in fill_values.items():
        X[col] = X[col].fillna(value)

    # 2. Encode categorical features as numbers
    X["Gender"] = X["Gender"].map({"male": 0, "female": 1})       # binary -> 0/1
    for port in ["C", "Q", "S"]:                              # one-hot encoding
        X[f"Embarked_{port}"] = (X["Embarked"] == port).astype(int)
    X = X.drop(columns="Embarked")

    return X
