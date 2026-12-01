import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor

import joblib


df = pd.read_csv("../data/cleaned_house_rent.csv")

# Drop date column if present

if "Posted On" in df.columns:
    df.drop("Posted On", axis=1, inplace=True)

# Encode categorical variables

label_encoders = {}

categorical_columns = df.select_dtypes(
    include=["object"]
).columns

for col in categorical_columns:

    encoder = LabelEncoder()

    df[col] = encoder.fit_transform(df[col])

    label_encoders[col] = encoder

# Features/Target

X = df.drop("Rent", axis=1)
y = df["Rent"]

# Train/Test Split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Linear Regression

linear_model = LinearRegression()

linear_model.fit(X_train, y_train)

# Decision Tree

tree_model = DecisionTreeRegressor(
    random_state=42
)

tree_model.fit(X_train, y_train)

# Random Forest

forest_model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

forest_model.fit(X_train, y_train)

# Save models

joblib.dump(
    linear_model,
    "../models/linear_regression.pkl"
)

joblib.dump(
    tree_model,
    "../models/decision_tree.pkl"
)

joblib.dump(
    forest_model,
    "../models/random_forest.pkl"
)

print("Models trained and saved successfully.")