"""Data preparation: load -> clean -> split -> save train/test files locally."""
import pandas as pd
from sklearn.model_selection import train_test_split

DATA_PATH = "tourism_project/data/tourism.csv"
TARGET = "ProdTaken"

df = pd.read_csv(DATA_PATH)
print("Loaded:", df.shape)

# --- cleaning ---------------------------------------------------------------
# Drop the unnamed index column and the CustomerID identifier (no predictive value)
df = df.drop(columns=[c for c in df.columns if c.startswith("Unnamed")] + ["CustomerID"])

# Fix inconsistent category labels
df["Gender"] = df["Gender"].replace({"Fe Male": "Female"})
df["MaritalStatus"] = df["MaritalStatus"].replace({"Unmarried": "Single"})

# Normalise whitespace in text columns, remove exact duplicates
for c in df.select_dtypes("object"):
    df[c] = df[c].str.strip()
before = len(df)
df = df.drop_duplicates()
print(f"Removed {before - len(df)} duplicate rows | cleaned shape: {df.shape}")

# --- split ------------------------------------------------------------------
X, y = df.drop(columns=[TARGET]), df[TARGET]
Xtrain, Xtest, ytrain, ytest = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

Xtrain.to_csv("Xtrain.csv", index=False)
Xtest.to_csv("Xtest.csv", index=False)
ytrain.to_csv("ytrain.csv", index=False)
ytest.to_csv("ytest.csv", index=False)
print(f"Train: {Xtrain.shape} | Test: {Xtest.shape}")
print("Train target rate:", round(ytrain.mean(), 3), "| Test target rate:", round(ytest.mean(), 3))
print("Saved Xtrain.csv, Xtest.csv, ytrain.csv, ytest.csv")
