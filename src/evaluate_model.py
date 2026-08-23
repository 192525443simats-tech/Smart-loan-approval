import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay
)

# Load processed dataset
data = pd.read_csv("dataset/processed_loan_data.csv")

# Features
X = data[
    [
        "Income",
        "Credit_Score",
        "Employment_Status",
        "Loan_Amount",
        "Repayment_History"
    ]
]

# Target
y = data["Loan_Approved"]

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.30,
    random_state=42,
    stratify=y
)

# Create Decision Tree
model = DecisionTreeClassifier(
    criterion="gini",
    max_depth=5,
    random_state=42
)

# Train
model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)

# Evaluation
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, zero_division=0)
recall = recall_score(y_test, y_pred, zero_division=0)
f1 = f1_score(y_test, y_pred, zero_division=0)

print("MODEL EVALUATION")
print("================")

print(f"Accuracy : {accuracy:.2f}")
print(f"Precision: {precision:.2f}")
print(f"Recall   : {recall:.2f}")
print(f"F1 Score : {f1:.2f}")

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)

print("\nCONFUSION MATRIX")
print("================")
print(cm)

# Display confusion matrix
display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Rejected", "Approved"]
)

display.plot()
plt.title("Loan Approval - Confusion Matrix")
plt.tight_layout()
plt.savefig("results/confusion_matrix.png")
plt.show()

# Display Decision Tree
plt.figure(figsize=(18, 10))

plot_tree(
    model,
    feature_names=[
        "Income",
        "Credit_Score",
        "Employment_Status",
        "Loan_Amount",
        "Repayment_History"
    ],
    class_names=["Rejected", "Approved"],
    filled=True
)

plt.title("Decision Tree for Smart Loan Approval")
plt.tight_layout()

plt.savefig("results/decision_tree.png")

plt.show()

print("\nGraphs saved successfully in results folder.")