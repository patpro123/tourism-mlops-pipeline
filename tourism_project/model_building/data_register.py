"""Data registration: validate the dataset stored in the repo and print a summary."""
import sys
import pandas as pd

DATA_PATH = "tourism_project/data/tourism.csv"
EXPECTED_COLUMNS = [
    "CustomerID", "ProdTaken", "Age", "TypeofContact", "CityTier", "DurationOfPitch", "Occupation", "Gender",
    "NumberOfPersonVisiting", "NumberOfFollowups", "ProductPitched", "PreferredPropertyStar", "MaritalStatus",
    "NumberOfTrips", "Passport", "PitchSatisfactionScore", "OwnCar", "NumberOfChildrenVisiting", "Designation",
    "MonthlyIncome",
]

df = pd.read_csv(DATA_PATH)

missing = [c for c in EXPECTED_COLUMNS if c not in df.columns]
if missing:
    sys.exit(f"VALIDATION FAILED - missing columns: {missing}")
if not set(df["ProdTaken"].dropna().unique()) <= {0, 1}:
    sys.exit("VALIDATION FAILED - ProdTaken must be binary (0/1)")

print("VALIDATION PASSED - all expected columns present")
print(f"Rows: {len(df)} | Columns: {df.shape[1]}")
print("\nDtypes:\n", df.dtypes.to_string())
print("\nMissing values:\n", df.isna().sum().to_string())
print("\nTarget distribution (ProdTaken):\n", df["ProdTaken"].value_counts(normalize=True).round(3).to_string())
print(f"\nDataset registered from: {DATA_PATH}")
