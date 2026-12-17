
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    roc_curve,
    precision_recall_curve
)

os.makedirs("data", exist_ok=True)
os.makedirs("outputs", exist_ok=True)

print("=" * 60)
print("ELEVATE LABS - TASK 4: LOGISTIC REGRESSION")
print("=" * 60)

# 1. Load dataset
dataset = load_breast_cancer(as_frame=True)
df = dataset.frame.copy()

df.to_csv("data/breast_cancer_dataset.csv", index=False)

X = df.drop(columns=["target"])
y = df["target"]

class_names = ["Malignant", "Benign"]

print("\n1. DATASET INFORMATION")
print("Dataset shape:", df.shape)
print("Features:", X.shape[1])
print("Samples:", X.shape[0])
print("Missing values:", df.isnull().sum().sum())
print("\nClass distribution:")
print(y.value_counts().rename(index={0: "Malignant", 1: "Benign"}))

# 2. Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Separate validation data for threshold selection
X_subtrain, X_val, y_subtrain, y_val = train_test_split(
    X_train,
    y_train,
    test_size=0.20,
    random_state=42,
    stratify=y_train
)

# 3. Build standardized Logistic Regression pipeline
def create_model():
    return Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(max_iter=5000))
    ])

validation_model = create_model()
validation_model.fit(X_subtrain, y_subtrain)

# 4. Tune classification threshold using validation data
validation_probabilities = validation_model.predict_proba(X_val)[:, 1]

precision_values, recall_values, thresholds = precision_recall_curve(
    y_val, validation_probabilities
)

f1_values = (
    2 * precision_values[:-1] * recall_values[:-1]
    / (precision_values[:-1] + recall_values[:-1] + 1e-10)
)

best_index = np.argmax(f1_values)
best_threshold = thresholds[best_index]

print("\n2. THRESHOLD TUNING")
print("Default threshold: 0.50")
print("Best validation threshold:", round(best_threshold, 4))
print("Best validation F1 score:", round(f1_values[best_index], 4))

# 5. Train final model on complete training data
model = create_model()
model.fit(X_train, y_train)

probabilities = model.predict_proba(X_test)[:, 1]

default_threshold = 0.50

default_predictions = (
    probabilities >= default_threshold
).astype(int)

tuned_predictions = (
    probabilities >= best_threshold
).astype(int)

# 6. Evaluation function
def evaluate_model(name, actual, predicted, probabilities):
    print(f"\n{name}")
    print("-" * 50)

    accuracy = accuracy_score(actual, predicted)
    precision = precision_score(actual, predicted, zero_division=0)
    recall = recall_score(actual, predicted, zero_division=0)
    f1 = f1_score(actual, predicted, zero_division=0)
    auc = roc_auc_score(actual, probabilities)

    print("Accuracy:", round(accuracy, 4))
    print("Precision:", round(precision, 4))
    print("Recall:", round(recall, 4))
    print("F1 Score:", round(f1, 4))
    print("ROC-AUC:", round(auc, 4))

    print("\nClassification Report:")
    print(classification_report(
        actual,
        predicted,
        target_names=class_names,
        zero_division=0
    ))

    return {
        "Model": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1,
        "ROC-AUC": auc
    }

# 7. Evaluate both thresholds
print("\n3. MODEL EVALUATION")

results = []

results.append(
    evaluate_model(
        "Default Threshold",
        y_test,
        default_predictions,
        probabilities
    )
)

results.append(
    evaluate_model(
        "Tuned Threshold",
        y_test,
        tuned_predictions,
        probabilities
    )
)

results_df = pd.DataFrame(results)
results_df.to_csv("outputs/model_metrics.csv", index=False)

# 8. Confusion matrices
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

for ax, predictions, title in zip(
    axes,
    [default_predictions, tuned_predictions],
    ["Default Threshold", "Tuned Threshold"]
):
    cm = confusion_matrix(y_test, predictions)

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        ax=ax
    )

    ax.set_title(title)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")

plt.tight_layout()
plt.savefig("outputs/confusion_matrices.png", dpi=300)
plt.close()

# 9. ROC curve
fpr, tpr, roc_thresholds = roc_curve(y_test, probabilities)
auc_value = roc_auc_score(y_test, probabilities)

plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr, label=f"Logistic Regression (AUC = {auc_value:.3f})")
plt.plot([0, 1], [0, 1], "k--", label="Random Classifier")

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("outputs/roc_curve.png", dpi=300)
plt.close()

# 10. Sigmoid function
z = np.linspace(-10, 10, 300)
sigmoid = 1 / (1 + np.exp(-z))

plt.figure(figsize=(8, 5))
plt.plot(z, sigmoid, linewidth=2)
plt.axhline(0.5, color="red", linestyle="--", label="Probability = 0.5")
plt.xlabel("Input (z)")
plt.ylabel("Probability")
plt.title("Sigmoid Function")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("outputs/sigmoid_function.png", dpi=300)
plt.close()

# 11. Threshold comparison
plt.figure(figsize=(8, 5))
plt.bar(
    ["Default", "Tuned"],
    [
        results_df.loc[0, "F1 Score"],
        results_df.loc[1, "F1 Score"]
    ]
)
plt.ylabel("F1 Score")
plt.title("Threshold Tuning Comparison")
plt.tight_layout()
plt.savefig("outputs/threshold_comparison.png", dpi=300)
plt.close()

# 12. Save predictions
prediction_results = pd.DataFrame({
    "Actual": y_test.values,
    "Probability": probabilities,
    "Default Prediction": default_predictions,
    "Tuned Prediction": tuned_predictions
})

prediction_results.to_csv("outputs/predictions.csv", index=False)

# 13. Save feature coefficients
classifier = model.named_steps["classifier"]

coefficients = pd.DataFrame({
    "Feature": X.columns,
    "Coefficient": classifier.coef_[0]
})

coefficients["Absolute Importance"] = coefficients["Coefficient"].abs()
coefficients = coefficients.sort_values(
    "Absolute Importance",
    ascending=False
)

coefficients.to_csv("outputs/feature_coefficients.csv", index=False)

print("\n4. TOP 10 FEATURE COEFFICIENTS")
print(coefficients.head(10).to_string(index=False))

# 14. Final summary
print("\n5. PROJECT SUMMARY")
print("Dataset: Breast Cancer Wisconsin")
print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))
print("Number of features:", X.shape[1])
print("Selected threshold:", round(best_threshold, 4))
print("Test ROC-AUC:", round(auc_value, 4))

print("\nAll outputs saved successfully!")
print("TASK 4 COMPLETED SUCCESSFULLY!")
print("=" * 60)
