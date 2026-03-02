import pandas as pd
from sklearn.model_selection import train_test_split
import yaml
import os

# Load params
params = yaml.safe_load(open("params.yaml"))

# Load raw data
df = pd.read_csv("data/raw/housing.csv")

# One-hot encode categorical column
df = pd.get_dummies(df, columns=["ocean_proximity"], drop_first=True)

# Split features and target
X = df.drop("median_house_value", axis=1)
y = df["median_house_value"]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=params["prepare"]["test_size"],
    random_state=params["prepare"]["random_state"]
)

# Create processed data directory
os.makedirs("data/processed", exist_ok=True)

# Save processed data
train_df = pd.concat([X_train, y_train], axis=1)
test_df = pd.concat([X_test, y_test], axis=1)

train_df.to_csv("data/processed/train.csv", index=False)
test_df.to_csv("data/processed/test.csv", index=False)
