
import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

# ==========================================
# STEP 1: DEFINE PATHS
# ==========================================

RESULTS_DIR = "results"
MODELS_DIR = "models"

os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)

print("\n========== ISOLATION FOREST ANOMALY DETECTION ==========")

# ==========================================
# STEP 2: LOAD PROCESSED DATA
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

print("\nProcessed data loaded successfully!")

print("Training data:", X_train.shape)
print("Testing data:", X_test.shape)

# ==========================================
# STEP 3: SELECT NORMAL TRAINING RECORDS
# ==========================================

X_normal = X_train[y_train == 0]

print("\nNormal training records:", len(X_normal))

# ==========================================
# STEP 4: INITIALIZE ISOLATION FOREST
# ==========================================

isolation_model = IsolationForest(
    n_estimators=200,
    contamination="auto",
    random_state=42,
    n_jobs=-1
)

print("\nTraining Isolation Forest...")

# Train only on normal machine records
isolation_model.fit(X_normal)

print("Isolation Forest training completed!")

# ==========================================
# STEP 5: PREDICT TEST ANOMALIES
# ==========================================

# Isolation Forest returns:
# 1  = Normal
# -1 = Anomaly

raw_predictions = isolation_model.predict(X_test)

# Convert predictions:
# 0 = Normal
# 1 = Anomaly

anomaly_predictions = np.where(
    raw_predictions == -1,
    1,
    0
)

# Higher score means more anomalous
anomaly_scores = -isolation_model.score_samples(X_test)

print("\nAnomaly predictions completed!")

# ==========================================
# STEP 6: CREATE RESULTS DATAFRAME
# ==========================================

anomaly_results = pd.DataFrame({
    "Actual Machine Failure": y_test.to_numpy(),
    "Anomaly Prediction": anomaly_predictions,
    "Anomaly Score": anomaly_scores
})

anomaly_results["Condition"] = np.where(
    anomaly_predictions == 1,
    "Anomaly",
    "Normal"
)

print("\n========== ANOMALY DISTRIBUTION ==========")

print(
    anomaly_results["Condition"].value_counts()
)

# ==========================================
# STEP 7: COMPARE WITH FAILURE LABELS
# ==========================================

print("\n========== COMPARISON WITH FAILURE LABELS ==========")

print(
    pd.crosstab(
        anomaly_results["Actual Machine Failure"],
        anomaly_results["Anomaly Prediction"],
        rownames=["Actual Failure"],
        colnames=["Predicted Anomaly"]
    )
)

# These are exploratory metrics only.
# Anomaly detection and machine failure
# are not exactly the same concept.

precision = precision_score(
    y_test,
    anomaly_predictions,
    zero_division=0
)

recall = recall_score(
    y_test,
    anomaly_predictions,
    zero_division=0
)

f1 = f1_score(
    y_test,
    anomaly_predictions,
    zero_division=0
)

print("\nExploratory comparison metrics:")
print("Precision:", round(precision, 4))
print("Recall:", round(recall, 4))
print("F1 Score:", round(f1, 4))

# ==========================================
# STEP 8: VISUALIZE ANOMALY DISTRIBUTION
# ==========================================

plt.figure(figsize=(7, 5))

sns.countplot(
    data=anomaly_results,
    x="Condition"
)

plt.title("Normal vs Anomalous Machine Records")
plt.xlabel("Detected Condition")
plt.ylabel("Number of Records")

plt.tight_layout()

plt.savefig(
    os.path.join(
        RESULTS_DIR,
        "anomaly_distribution.png"
    )
)

plt.show()

# ==========================================
# STEP 9: VISUALIZE ANOMALY SCORES
# ==========================================

plt.figure(figsize=(8, 5))

sns.histplot(
    data=anomaly_results,
    x="Anomaly Score",
    hue="Condition",
    bins=40,
    kde=True
)

plt.title("Distribution of Isolation Forest Anomaly Scores")
plt.xlabel("Anomaly Score (Higher = More Unusual)")
plt.ylabel("Frequency")

plt.tight_layout()

plt.savefig(
    os.path.join(
        RESULTS_DIR,
        "anomaly_score_distribution.png"
    )
)

plt.show()

# ==========================================
# STEP 10: VISUALIZE ANOMALIES VS FAILURES
# ==========================================

plt.figure(figsize=(7, 5))

sns.countplot(
    data=anomaly_results,
    x="Actual Machine Failure",
    hue="Condition"
)

plt.title("Anomaly Detection vs Actual Machine Failure")
plt.xlabel("Actual Machine Failure (0 = Normal, 1 = Failure)")
plt.ylabel("Number of Records")

plt.tight_layout()

plt.savefig(
    os.path.join(
        RESULTS_DIR,
        "anomaly_vs_failure.png"
    )
)

plt.show()

# ==========================================
# STEP 11: SAVE ANOMALY RESULTS
# ==========================================

anomaly_results.to_csv(
    os.path.join(
        RESULTS_DIR,
        "anomaly_results.csv"
    ),
    index=False
)

# ==========================================
# STEP 12: SAVE TRAINED MODEL
# ==========================================

joblib.dump(
    isolation_model,
    os.path.join(
        MODELS_DIR,
        "isolation_forest.pkl"
    )
)

print("\nIsolation Forest model saved successfully!")

print("\nAnomaly analysis files saved inside results folder.")

print("\n========== ANOMALY DETECTION COMPLETED ==========")
