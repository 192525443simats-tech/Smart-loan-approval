import pandas as pd
import joblib

# Load trained model
model = joblib.load("results/loan_decision_tree.pkl")

print("===================================")
print("     SMART LOAN APPROVAL SYSTEM")
print("===================================")

# Get customer details
income = float(input("Enter annual income: "))
credit_score = float(input("Enter credit score: "))

employment = input(
    "Enter employment status (Employed/Unemployed): "
).strip()

loan_amount = float(input("Enter loan amount: "))

repayment = input(
    "Enter repayment history (Poor/Average/Good): "
).strip()

# Convert employment status
if employment.lower() == "employed":
    employment_value = 1
else:
    employment_value = 0

# Convert repayment history
if repayment.lower() == "poor":
    repayment_value = 0
elif repayment.lower() == "average":
    repayment_value = 1
else:
    repayment_value = 2

# Create customer data
new_customer = pd.DataFrame(
    [[
        income,
        credit_score,
        employment_value,
        loan_amount,
        repayment_value
    ]],
    columns=[
        "Income",
        "Credit_Score",
        "Employment_Status",
        "Loan_Amount",
        "Repayment_History"
    ]
)

# Predict
prediction = model.predict(new_customer)[0]

print("\n===================================")

if prediction == 1:
    print("LOAN STATUS: APPROVED")
else:
    print("LOAN STATUS: REJECTED")

print("===================================")

