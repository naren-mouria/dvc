import pandas as pd
import joblib
import json
import os
import numpy as np
from sklearn.metrics import mean_squared_error

# Load model
model = joblib.load("models/model.pkl")

# Load test data
test_df = pd.read_csv("data/processed/test.csv")

X_test = test_df.drop("median_house_value", axis=1)
y_test = test_df["median_house_value"]

# Predict
preds = model.predict(X_test)

# Compute RMSE (version-safe)
mse = mean_squared_error(y_test, preds)
rmse = np.sqrt(mse)

# Save metrics
os.makedirs("metrics", exist_ok=True)

with open("metrics/scores.json", "w") as f:
    json.dump({"rmse": rmse}, f, indent=4)
