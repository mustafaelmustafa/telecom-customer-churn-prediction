import pandas as pd
from pathlib import Path

# Locate the project folder
project_folder = Path(__file__).resolve().parent

# Load the customer dataset
file_path = project_folder / "data" / "Telco-Customer-Churn.csv"
df = pd.read_csv(file_path)

# Display dataset information
print("========== DATASET INFORMATION ==========")

print("\nNumber of customers and columns:")
print(df.shape)

print("\nColumn names:")
print(df.columns.tolist())

print("\nFirst 5 customers:")
print(df.head())

print("\nCustomer Churn Distribution:")
print(df["Churn"].value_counts())

print("\nDataset inspection completed!")

print("\nMissing Values:")
print(df.isnull().sum())

print("\nData Types:")
print(df.dtypes)

print("\nEmpty TotalCharges:")
print(
    df["TotalCharges"].astype(str).str.strip().eq("").sum()
)
# Investigate empty TotalCharges records
empty_rows = df["TotalCharges"].astype(str).str.strip().eq("")

print("\nCustomers with empty TotalCharges:")
print(
    df.loc[
        empty_rows,
        ["customerID", "tenure", "MonthlyCharges", "TotalCharges", "Churn"]
    ]
)