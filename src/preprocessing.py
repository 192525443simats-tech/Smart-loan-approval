import pandas as pd

# Load the original dataset
data = pd.read_csv("dataset/loan_data.csv")

print("ORIGINAL DATASET")
print("================")
print(data)

# Encode Employment Status
data["Employment_Status"] = data["Employment_Status"].map({
    "Unemployed": 0,
    "Employed": 1
})

# Encode Repayment History
data["Repayment_History"] = data["Repayment_History"].map({
    "Poor": 0,
    "Average": 1,
    "Good": 2
})

# Encode Loan Approval
data["Loan_Approved"] = data["Loan_Approved"].map({
    "No": 0,
    "Yes": 1
})

print("\nPREPROCESSED DATASET")
print("===================")
print(data)

# Save the processed dataset
data.to_csv(
    "dataset/processed_loan_data.csv",
    index=False
)

print("\nProcessed dataset saved successfully.")