import pandas as pd
import joblib
import json
import os
from sklearn.metrics import mean_squared_error

model = joblib.load("models/model.pkl")

test_df = pd.read_csv("data/processed/test.csv")

X_test = test_df.drop("median_house_value", axis=1)
y_test = test_df["median_house_value"]

preds = model.predict(X_test)

rmse = mean_squared_error(y_test, preds, squared=False)

os.makedirs("metrics", exist_ok=True)

with open("metrics/scores.json", "w") as f:
    json.dump({"rmse": rmse}, f)
