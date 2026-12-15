import pandas as pd
from pathlib import Path

# 1. Define project paths
PROJECT_DIR = Path(__file__).resolve().parent

RAW_DATA_PATH = PROJECT_DIR / "data" / "Telco-Customer-Churn.csv"
CLEAN_DATA_PATH = PROJECT_DIR / "data" / "Telco-Customer-Churn-cleaned.csv"


# 2. Load the original dataset
df = pd.read_csv(RAW_DATA_PATH)

print("Original dataset loaded successfully.")
print(f"Original shape: {df.shape}")


# 3. Clean column names and text values
df.columns = df.columns.str.strip()

text_columns = df.select_dtypes(include=["str"]).columns

for column in text_columns:
    df[column] = df[column].str.strip()


# 4. Convert TotalCharges into numeric values
df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"],
    errors="coerce"
)


# 5. Investigate missing TotalCharges values
missing_mask = df["TotalCharges"].isna()

print(f"\nMissing TotalCharges values: {missing_mask.sum()}")

# Verify that missing values belong to customers
# whose recorded tenure is zero.
if missing_mask.any():
    missing_customers = df.loc[missing_mask]

    if not (missing_customers["tenure"] == 0).all():
        raise ValueError(
            "Unexpected missing TotalCharges values found."
        )

    # These customers have zero recorded subscription months.
    df.loc[missing_mask, "TotalCharges"] = 0.0

    print("Missing TotalCharges values handled successfully.")


# 6. Validate customer IDs
if df["customerID"].duplicated().any():
    raise ValueError("Duplicate customer IDs found.")

# 7. Validate the target column
allowed_churn_values = {"Yes", "No"}

if not set(df["Churn"].unique()).issubset(allowed_churn_values):
    raise ValueError("Unexpected values found in Churn column.")


# 8. Validate the cleaned dataset
if df.isnull().sum().sum() != 0:
    raise ValueError("Missing values remain in the dataset.")

print("\nCleaned dataset information:")
df.info()

print("\nChurn distribution:")
print(df["Churn"].value_counts())


# 9. Save the cleaned dataset
df.to_csv(CLEAN_DATA_PATH, index=False)

print("\nData preprocessing completed successfully.")
print(f"Cleaned file saved to: {CLEAN_DATA_PATH}")