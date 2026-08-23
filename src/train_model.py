import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)
# Load the preprocessed dataset
data = pd.read_csv("dataset/processed_loan_data.csv")

# Input features
X = data[
    [
        "Income",
        "Credit_Score",
        "Employment_Status",
        "Loan_Amount",
        "Repayment_History"
    ]
]

# Target variable
y = data["Loan_Approved"]

# Split dataset into training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.30,
    random_state=42,
    stratify=y
)

print("DATASET SPLIT")
print("=============")
print("Training samples:", len(X_train))
print("Testing samples :", len(X_test))

# Create Decision Tree model
model = DecisionTreeClassifier(
    criterion="gini",
    max_depth=5,
    random_state=42
)

# Train the model
model.fit(X_train, y_train)

print("\nDecision Tree training completed!")

# Make predictions
y_pred = model.predict(X_test)

# Calculate evaluation metrics
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

print("\nMODEL PERFORMANCE")
print("=================")
print(f"Accuracy : {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall   : {recall:.4f}")
print(f"F1 Score : {f1:.4f}")

print("\nACTUAL VALUES")
print("=============")
print(y_test.values)

print("\nPREDICTED VALUES")
print("================")
print(y_pred)
# Save trained model
joblib.dump(model, "results/loan_decision_tree.pkl")

print("\nModel saved successfully.")