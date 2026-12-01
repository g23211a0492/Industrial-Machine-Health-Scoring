
import os
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_curve,
    precision_recall_curve
)

# ==========================================
# STEP 1: DEFINE FILE PATHS
# ==========================================

RESULTS_DIR = "results"
MODELS_DIR = "models"

os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)

print("\n========== MACHINE LEARNING MODEL TRAINING ==========")

# ==========================================
# STEP 2: LOAD PROCESSED DATA
# ==========================================

X_train = pd.read_csv(os.path.join(RESULTS_DIR, "X_train.csv"))
X_test = pd.read_csv(os.path.join(RESULTS_DIR, "X_test.csv"))

y_train = pd.read_csv(os.path.join(RESULTS_DIR, "y_train.csv")).squeeze()
y_test = pd.read_csv(os.path.join(RESULTS_DIR, "y_test.csv")).squeeze()

print("\nProcessed data loaded successfully!")

print("Training data:", X_train.shape)
print("Testing data:", X_test.shape)

# ==========================================
# STEP 3: CHECK CLASS DISTRIBUTION
# ==========================================

print("\nTraining class distribution:")
print(y_train.value_counts())

print("\nTesting class distribution:")
print(y_test.value_counts())

# ==========================================
# STEP 4: INITIALIZE MODELS
# ==========================================

models = {
    "Random Forest": RandomForestClassifier(
        n_estimators=300,
        random_state=42,
        class_weight="balanced_subsample",
        n_jobs=-1
    ),

    "Logistic Regression": LogisticRegression(
        max_iter=2000,
        class_weight="balanced",
        random_state=42
    )
}

# ==========================================
# STEP 5: TRAIN AND EVALUATE MODELS
# ==========================================

metrics_list = []
trained_models = {}

for model_name, model in models.items():

    print("\n===================================")
    print("Training:", model_name)
    print("===================================")

    # Train model
    model.fit(X_train, y_train)

    # Predict test data
    y_pred = model.predict(X_test)

    # Predict failure probabilities
    y_probability = model.predict_proba(X_test)[:, 1]

    # Calculate evaluation metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, zero_division=0)
    recall = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    roc_auc = roc_auc_score(y_test, y_probability)
    pr_auc = average_precision_score(y_test, y_probability)

    print("\nMODEL PERFORMANCE")
    print("Accuracy:", round(accuracy, 4))
    print("Precision:", round(precision, 4))
    print("Recall:", round(recall, 4))
    print("F1 Score:", round(f1, 4))
    print("ROC-AUC:", round(roc_auc, 4))
    print("Average Precision:", round(pr_auc, 4))

    print("\nCLASSIFICATION REPORT")
    print(classification_report(
        y_test,
        y_pred,
        zero_division=0
    ))

    # Store metrics
    metrics_list.append({
        "Model": model_name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1,
        "ROC-AUC": roc_auc,
        "Average Precision": pr_auc
    })

    trained_models[model_name] = model

    # Save trained model
    model_filename = (
        "random_forest.pkl"
        if model_name == "Random Forest"
        else "logistic_regression.pkl"
    )

    joblib.dump(
        model,
        os.path.join(MODELS_DIR, model_filename)
    )

    # ======================================
    # STEP 6: CONFUSION MATRIX
    # ======================================

    cm = confusion_matrix(y_test, y_pred)

    plt.figure(figsize=(6, 5))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Normal", "Failure"],
        yticklabels=["Normal", "Failure"]
    )

    plt.title(f"{model_name} - Confusion Matrix")
    plt.xlabel("Predicted Condition")
    plt.ylabel("Actual Condition")
    plt.tight_layout()

    filename = model_name.lower().replace(" ", "_")

    plt.savefig(
        os.path.join(
            RESULTS_DIR,
            filename + "_confusion_matrix.png"
        )
    )

    plt.show()

    # ======================================
    # STEP 7: ROC CURVE
    # ======================================

    fpr, tpr, thresholds = roc_curve(
        y_test,
        y_probability
    )

    plt.figure(figsize=(7, 5))

    plt.plot(
        fpr,
        tpr,
        label=f"{model_name} (AUC = {roc_auc:.3f})"
    )

    plt.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        label="Random Classifier"
    )

    plt.title(f"{model_name} - ROC Curve")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        os.path.join(
            RESULTS_DIR,
            filename + "_roc_curve.png"
        )
    )

    plt.show()

    # ======================================
    # STEP 8: PRECISION-RECALL CURVE
    # ======================================

    precision_values, recall_values, pr_thresholds = (
        precision_recall_curve(y_test, y_probability)
    )

    plt.figure(figsize=(7, 5))

    plt.plot(
        recall_values,
        precision_values,
        label=f"{model_name} (AP = {pr_auc:.3f})"
    )

    plt.title(f"{model_name} - Precision Recall Curve")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        os.path.join(
            RESULTS_DIR,
            filename + "_precision_recall_curve.png"
        )
    )

    plt.show()

# ==========================================
# STEP 9: COMPARE MODEL PERFORMANCE
# ==========================================

metrics_df = pd.DataFrame(metrics_list)

print("\n========== MODEL COMPARISON ==========")
print(metrics_df.to_string(index=False))

metrics_df.to_csv(
    os.path.join(RESULTS_DIR, "model_comparison.csv"),
    index=False
)

# ==========================================
# STEP 10: SAVE MODEL COMPARISON GRAPH
# ==========================================

comparison_metrics = [
    "Accuracy",
    "Precision",
    "Recall",
    "F1 Score",
    "ROC-AUC",
    "Average Precision"
]

metrics_df.set_index("Model")[comparison_metrics].plot(
    kind="bar",
    figsize=(11, 6)
)

plt.title("Machine Learning Model Performance Comparison")
plt.ylabel("Score")
plt.ylim(0, 1.05)
plt.xticks(rotation=0)
plt.legend(loc="lower right")
plt.tight_layout()

plt.savefig(
    os.path.join(RESULTS_DIR, "model_comparison.png")
)

plt.show()

# ==========================================
# STEP 11: SAVE TRAINING SUMMARY
# ==========================================

with open(
    os.path.join(RESULTS_DIR, "training_summary.txt"),
    "w"
) as file:

    file.write("MACHINE LEARNING TRAINING SUMMARY\n\n")
    file.write(metrics_df.to_string(index=False))
    file.write("\n\nBoth trained models have been saved.")

print("\nBoth models saved successfully!")
print("Model files are available inside the models folder.")

print("\nEvaluation graphs saved inside the results folder.")

print("\n========== MODEL TRAINING COMPLETED ==========")
