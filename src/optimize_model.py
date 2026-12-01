
import os
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    accuracy_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report,
    precision_recall_curve
)

# ==========================================
# STEP 1: DEFINE PATHS
# ==========================================

RESULTS_DIR = "results"
MODELS_DIR = "models"

os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)

print("\n========== RANDOM FOREST OPTIMIZATION ==========")

# ==========================================
# STEP 2: LOAD TRAINING AND TESTING DATA
# ==========================================

X_train = pd.read_csv(
    os.path.join(RESULTS_DIR, "X_train.csv")
)

X_test = pd.read_csv(
    os.path.join(RESULTS_DIR, "X_test.csv")
)

y_train = pd.read_csv(
    os.path.join(RESULTS_DIR, "y_train.csv")
).squeeze()

y_test = pd.read_csv(
    os.path.join(RESULTS_DIR, "y_test.csv")
).squeeze()

print("\nData loaded successfully!")
print("Training records:", len(X_train))
print("Testing records:", len(X_test))

# ==========================================
# STEP 3: CREATE TRAINING AND VALIDATION SETS
# ==========================================

X_subtrain, X_validation, y_subtrain, y_validation = (
    train_test_split(
        X_train,
        y_train,
        test_size=0.20,
        random_state=42,
        stratify=y_train
    )
)

print("\nInternal data split:")
print("Model training records:", len(X_subtrain))
print("Validation records:", len(X_validation))

# ==========================================
# STEP 4: TRAIN RANDOM FOREST
# ==========================================

rf_model = RandomForestClassifier(
    n_estimators=300,
    random_state=42,
    class_weight="balanced_subsample",
    n_jobs=-1
)

print("\nTraining Random Forest...")

rf_model.fit(X_subtrain, y_subtrain)

print("Initial model training completed!")

# ==========================================
# STEP 5: PREDICT VALIDATION PROBABILITIES
# ==========================================

validation_probabilities = rf_model.predict_proba(
    X_validation
)[:, 1]

# ==========================================
# STEP 6: FIND BEST THRESHOLD USING F1 SCORE
# ==========================================

precision_values, recall_values, thresholds = (
    precision_recall_curve(
        y_validation,
        validation_probabilities
    )
)

f1_values = (
    2 * precision_values[:-1] * recall_values[:-1]
    /
    (
        precision_values[:-1]
        + recall_values[:-1]
        + 1e-10
    )
)

best_index = np.argmax(f1_values)

best_threshold = float(thresholds[best_index])
best_validation_f1 = float(f1_values[best_index])

print("\n========== THRESHOLD OPTIMIZATION ==========")

print("Selected threshold:", round(best_threshold, 4))
print("Validation F1-score:", round(best_validation_f1, 4))

# ==========================================
# STEP 7: DISPLAY THRESHOLD COMPARISON
# ==========================================

threshold_results = pd.DataFrame({
    "Threshold": thresholds,
    "Precision": precision_values[:-1],
    "Recall": recall_values[:-1],
    "F1 Score": f1_values
})

threshold_results.to_csv(
    os.path.join(
        RESULTS_DIR,
        "threshold_comparison.csv"
    ),
    index=False
)

plt.figure(figsize=(9, 5))

plt.plot(
    thresholds,
    precision_values[:-1],
    label="Precision"
)

plt.plot(
    thresholds,
    recall_values[:-1],
    label="Recall"
)

plt.plot(
    thresholds,
    f1_values,
    label="F1 Score"
)

plt.axvline(
    best_threshold,
    linestyle="--",
    label=f"Selected threshold = {best_threshold:.3f}"
)

plt.xlabel("Probability Threshold")
plt.ylabel("Score")
plt.title("Random Forest Threshold Optimization")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    os.path.join(
        RESULTS_DIR,
        "threshold_optimization.png"
    )
)

plt.show()

# ==========================================
# STEP 8: RETRAIN USING ALL TRAINING DATA
# ==========================================

print("\nRetraining Random Forest using all training data...")

optimized_model = RandomForestClassifier(
    n_estimators=300,
    random_state=42,
    class_weight="balanced_subsample",
    n_jobs=-1
)

optimized_model.fit(X_train, y_train)

print("Final model training completed!")

# ==========================================
# STEP 9: EVALUATE ON UNTOUCHED TEST DATA
# ==========================================

test_probabilities = optimized_model.predict_proba(
    X_test
)[:, 1]

test_predictions = (
    test_probabilities >= best_threshold
).astype(int)

accuracy = accuracy_score(y_test, test_predictions)

precision = precision_score(
    y_test,
    test_predictions,
    zero_division=0
)

recall = recall_score(
    y_test,
    test_predictions,
    zero_division=0
)

f1 = f1_score(
    y_test,
    test_predictions,
    zero_division=0
)

roc_auc = roc_auc_score(
    y_test,
    test_probabilities
)

average_precision = average_precision_score(
    y_test,
    test_probabilities
)

print("\n========== OPTIMIZED MODEL PERFORMANCE ==========")

print("Selected threshold:", round(best_threshold, 4))
print("Accuracy:", round(accuracy, 4))
print("Precision:", round(precision, 4))
print("Recall:", round(recall, 4))
print("F1 Score:", round(f1, 4))
print("ROC-AUC:", round(roc_auc, 4))
print("Average Precision:", round(average_precision, 4))

print("\nClassification Report:")
print(
    classification_report(
        y_test,
        test_predictions,
        zero_division=0
    )
)

# ==========================================
# STEP 10: GENERATE CONFUSION MATRIX
# ==========================================

cm = confusion_matrix(
    y_test,
    test_predictions
)

plt.figure(figsize=(6, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Greens",
    xticklabels=["Normal", "Failure"],
    yticklabels=["Normal", "Failure"]
)

plt.title("Optimized Random Forest - Confusion Matrix")
plt.xlabel("Predicted Condition")
plt.ylabel("Actual Condition")
plt.tight_layout()

plt.savefig(
    os.path.join(
        RESULTS_DIR,
        "optimized_random_forest_confusion_matrix.png"
    )
)

plt.show()

# ==========================================
# STEP 11: SAVE OPTIMIZED MODEL
# ==========================================

joblib.dump(
    optimized_model,
    os.path.join(
        MODELS_DIR,
        "optimized_random_forest.pkl"
    )
)

# Save selected threshold
with open(
    os.path.join(
        MODELS_DIR,
        "optimal_threshold.json"
    ),
    "w"
) as file:

    json.dump(
        {"threshold": best_threshold},
        file,
        indent=4
    )

# ==========================================
# STEP 12: SAVE FINAL METRICS
# ==========================================

optimized_results = pd.DataFrame([{
    "Model": "Optimized Random Forest",
    "Threshold": best_threshold,
    "Accuracy": accuracy,
    "Precision": precision,
    "Recall": recall,
    "F1 Score": f1,
    "ROC-AUC": roc_auc,
    "Average Precision": average_precision
}])

optimized_results.to_csv(
    os.path.join(
        RESULTS_DIR,
        "optimized_model_results.csv"
    ),
    index=False
)

print("\nOptimized model saved successfully!")
print("Selected threshold saved successfully!")
print("Evaluation results saved successfully!")

print("\n========== OPTIMIZATION COMPLETED ==========")
