import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


df = pd.read_csv("../data/cleaned_house_rent.csv")

if "Posted On" in df.columns:
    df.drop("Posted On", axis=1, inplace=True)

categorical_columns = df.select_dtypes(
    include=["object"]
).columns

for col in categorical_columns:

    encoder = LabelEncoder()

    df[col] = encoder.fit_transform(df[col])

X = df.drop("Rent", axis=1)
y = df["Rent"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

models = {
    "Linear Regression":
        joblib.load(
            "../models/linear_regression.pkl"
        ),

    "Decision Tree":
        joblib.load(
            "../models/decision_tree.pkl"
        ),

    "Random Forest":
        joblib.load(
            "../models/random_forest.pkl"
        )
}

print("=" * 60)
print("MODEL PERFORMANCE")
print("=" * 60)

for name, model in models.items():

    predictions = model.predict(X_test)

    mae = mean_absolute_error(
        y_test,
        predictions
    )

    mse = mean_squared_error(
        y_test,
        predictions
    )

    rmse = np.sqrt(mse)

    r2 = r2_score(
        y_test,
        predictions
    )

    print(f"\n{name}")
    print("-" * 40)
    print(f"MAE  : {mae:.2f}")
    print(f"MSE  : {mse:.2f}")
    print(f"RMSE : {rmse:.2f}")
    print(f"R²   : {r2:.4f}")