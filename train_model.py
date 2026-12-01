
import pandas as pd
import matplotlib.pyplot as plt
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    ConfusionMatrixDisplay
)

# Load dataset
df = pd.read_csv("student_attendance.csv")

# Input features
X = df[
    [
        "Current_Attendance",
        "Previous_Attendance",
        "Absences_Last_Month",
        "Study_Hours",
        "Assignment_Score",
        "Previous_Semester_Marks",
        "Internal_Marks"
    ]
]

# Target variable
y = df["Next_Month_Status"]

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Define models
models = {
    "Logistic Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(max_iter=1000))
    ]),

    "Decision Tree": DecisionTreeClassifier(
        max_depth=5,
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        max_depth=5,
        random_state=42
    )
}

# Train and evaluate models
results = []

for name, model in models.items():

    print("\nTraining:", name)

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(
        y_test, predictions, pos_label="At Risk"
    )
    recall = recall_score(
        y_test, predictions, pos_label="At Risk"
    )
    f1 = f1_score(
        y_test, predictions, pos_label="At Risk"
    )

    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1
    })

    print("Accuracy:", round(accuracy * 100, 2), "%")
    print(classification_report(y_test, predictions))

# Compare model performance
results_df = pd.DataFrame(results)

print("\nMODEL COMPARISON")
print(results_df.to_string(index=False))

# Select best model based on F1 score
best_index = results_df["F1 Score"].idxmax()
best_name = results_df.loc[best_index, "Model"]
best_model = models[best_name]

# Save the best model
joblib.dump(best_model, "model/best_model.pkl")

print("\nBest Model:", best_name)
print("Model saved successfully!")

# Plot model comparison
results_df.set_index("Model")[
    ["Accuracy", "Precision", "Recall", "F1 Score"]
].plot(kind="bar", figsize=(10, 6))

plt.title("Machine Learning Model Comparison")
plt.ylabel("Score")
plt.ylim(0, 1.05)
plt.xticks(rotation=15)
plt.tight_layout()
plt.show()

# Display confusion matrix for best model
best_predictions = best_model.predict(X_test)

ConfusionMatrixDisplay.from_predictions(
    y_test,
    best_predictions,
    labels=["Safe", "At Risk"],
    cmap="Blues"
)

plt.title("Confusion Matrix - " + best_name)
plt.tight_layout()
plt.show()
