from flask import Flask, render_template, request
import pandas as pd
import joblib

app = Flask(__name__)

# Load trained Decision Tree model
model = joblib.load("results/loan_decision_tree.pkl")


@app.route("/", methods=["GET", "POST"])
def home():

    prediction = None

    if request.method == "POST":

        income = float(request.form["income"])
        credit_score = float(request.form["credit_score"])
        employment = request.form["employment"]
        loan_amount = float(request.form["loan_amount"])
        repayment = request.form["repayment"]

        # Convert employment status
        if employment == "Employed":
            employment_value = 1
        else:
            employment_value = 0

        # Convert repayment history
        if repayment == "Poor":
            repayment_value = 0
        elif repayment == "Average":
            repayment_value = 1
        else:
            repayment_value = 2

        # Create customer data
        customer = pd.DataFrame(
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
        result = model.predict(customer)[0]

        if result == 1:
            prediction = "LOAN APPROVED"
        else:
            prediction = "LOAN REJECTED"

    return render_template(
        "index.html",
        prediction=prediction
    )


if __name__ == "__main__":
    app.run(debug=True)