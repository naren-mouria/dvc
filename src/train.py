import pandas as pd
import yaml
import joblib
from sklearn.ensemble import RandomForestRegressor
import os

params = yaml.safe_load(open("params.yaml"))

train_df = pd.read_csv("data/processed/train.csv")

X_train = train_df.drop("median_house_value", axis=1)
y_train = train_df["median_house_value"]

model = RandomForestRegressor(
    n_estimators=params["train"]["n_estimators"],
    max_depth=params["train"]["max_depth"],
    random_state=42
)

model.fit(X_train, y_train)

os.makedirs("models", exist_ok=True)
joblib.dump(model, "models/model.pkl")
