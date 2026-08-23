import pandas as pd

# Load dataset
data = pd.read_csv("dataset/loan_data.csv")

print("SMART LOAN APPROVAL DATASET")
print("============================")

print(data)

print("\nDataset Shape:")
print(data.shape)

print("\nMissing Values:")
print(data.isnull().sum())