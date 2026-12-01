
import os
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split

# ==========================================
# STEP 1: DEFINE PATHS
# ==========================================

DATA_PATH = "datasets/ai4i2020.csv"
RESULTS_DIR = "results"
MODELS_DIR = "models"

os.makedirs(RESULTS_DIR, exist_ok=True)

print("\n========== INDUSTRIAL EQUIPMENT HEALTH SCORING ==========")

# ==========================================
# STEP 2: LOAD DATASET AND SAVED MODELS
# ==========================================

df = pd.read_csv(DATA_PATH)

preprocessor = joblib.load(
    os.path.join(MODELS_DIR, "preprocessor.pkl")
)

failure_model = joblib.load(
    os.path.join(MODELS_DIR, "optimized_random_forest.pkl")
)

anomaly_model = joblib.load(
    os.path.join(MODELS_DIR, "isolation_forest.pkl")
)

with open(
    os.path.join(MODELS_DIR, "optimal_threshold.json"),
    "r"
) as file:
    threshold = json.load(file)["threshold"]

print("\nDataset and trained models loaded successfully!")
print("Failure prediction threshold:", threshold)

# ==========================================
# STEP 3: SELECT SENSOR FEATURES
# ==========================================

features = [
    "Type",
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]"
]

target = "Machine failure"

X = df[features].copy()
y = df[target].copy()

# ==========================================
# STEP 4: RECREATE THE ORIGINAL DATA SPLIT
# ==========================================

X_train_raw, X_test_raw, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTest records selected:", len(X_test_raw))

# ==========================================
# STEP 5: PREPROCESS TEST SENSOR READINGS
# ==========================================

X_test_processed = preprocessor.transform(X_test_raw)

feature_names = preprocessor.get_feature_names_out()

X_test_processed = pd.DataFrame(
    X_test_processed,
    columns=feature_names,
    index=X_test_raw.index
)

print("\nSensor readings preprocessed successfully!")

# ==========================================
# STEP 6: CALCULATE FAILURE RISK
# ==========================================

failure_probability = failure_model.predict_proba(
    X_test_processed
)[:, 1]

failure_risk = failure_probability * 100

failure_prediction = (
    failure_probability >= threshold
).astype(int)

# ==========================================
# STEP 7: CALCULATE ANOMALY SEVERITY
# ==========================================

# Load processed normal training records
X_train_processed = pd.read_csv(
    os.path.join(RESULTS_DIR, "X_train.csv")
)

y_train_saved = pd.read_csv(
    os.path.join(RESULTS_DIR, "y_train.csv")
).squeeze()

X_normal_train = X_train_processed[
    y_train_saved.to_numpy() == 0
]

# Get anomaly scores for normal training records
normal_scores = anomaly_model.score_samples(
    X_normal_train
)

# Get anomaly scores for test records
test_scores = anomaly_model.score_samples(
    X_test_processed
)

# Establish normal-operation reference limits
lower_limit = np.percentile(normal_scores, 1)
upper_limit = np.percentile(normal_scores, 5)

if upper_limit <= lower_limit:
    raise ValueError(
        "Unable to calculate anomaly reference limits."
    )

# Convert unusualness into a 0-100 severity scale
anomaly_severity = np.clip(
    (upper_limit - test_scores) /
    (upper_limit - lower_limit) * 100,
    0,
    100
)

print("\nFailure risk and anomaly severity calculated!")

# ==========================================
# STEP 8: CALCULATE EQUIPMENT HEALTH SCORE
# ==========================================

risk_score = (
    0.70 * failure_risk +
    0.30 * anomaly_severity
)

health_score = 100 - risk_score

health_score = np.clip(
    health_score,
    0,
    100
)

# ==========================================
# STEP 9: ASSIGN HEALTH CATEGORY
# ==========================================

def get_health_category(score):

    if score >= 80:
        return "Healthy"

    elif score >= 60:
        return "Good"

    elif score >= 40:
        return "Warning"

    elif score >= 20:
        return "Poor"

    else:
        return "Critical"


def get_recommendation(category):

    recommendations = {
        "Healthy": "Continue routine monitoring.",
        "Good": "Monitor operating trends.",
        "Warning": "Schedule equipment inspection.",
        "Poor": "Prioritize maintenance inspection.",
        "Critical": "Urgent engineering inspection required."
    }

    return recommendations[category]


health_categories = [
    get_health_category(score)
    for score in health_score
]

recommendations = [
    get_recommendation(category)
    for category in health_categories
]

# ==========================================
# STEP 10: CREATE FINAL RESULTS
# ==========================================

health_results = pd.DataFrame({
    "UDI": df.loc[X_test_raw.index, "UDI"].to_numpy(),
    "Product ID": df.loc[X_test_raw.index, "Product ID"].to_numpy(),
    "Machine Type": X_test_raw["Type"].to_numpy(),
    "Air Temperature [K]": X_test_raw["Air temperature [K]"].to_numpy(),
    "Process Temperature [K]": X_test_raw["Process temperature [K]"].to_numpy(),
    "Rotational Speed [rpm]": X_test_raw["Rotational speed [rpm]"].to_numpy(),
    "Torque [Nm]": X_test_raw["Torque [Nm]"].to_numpy(),
    "Tool Wear [min]": X_test_raw["Tool wear [min]"].to_numpy(),
    "Actual Machine Failure": y_test.to_numpy(),
    "Failure Probability (%)": failure_risk,
    "Predicted Failure": failure_prediction,
    "Anomaly Severity (%)": anomaly_severity,
    "Health Score": health_score,
    "Health Category": health_categories,
    "Maintenance Recommendation": recommendations
})

# ==========================================
# STEP 11: DISPLAY SAMPLE RESULTS
# ==========================================

print("\n========== SAMPLE EQUIPMENT HEALTH RESULTS ==========")

print(
    health_results.head(10).to_string(index=False)
)

# ==========================================
# STEP 12: DISPLAY CATEGORY DISTRIBUTION
# ==========================================

print("\n========== HEALTH CATEGORY DISTRIBUTION ==========")

print(
    health_results["Health Category"].value_counts()
)

# ==========================================
# STEP 13: SAVE HEALTH RESULTS
# ==========================================

health_results.to_csv(
    os.path.join(
        RESULTS_DIR,
        "equipment_health_scores.csv"
    ),
    index=False
)

# ==========================================
# STEP 14: GENERATE HEALTH SCORE GRAPH
# ==========================================

plt.figure(figsize=(9, 5))

sns.histplot(
    data=health_results,
    x="Health Score",
    bins=30,
    kde=True
)

plt.title("Industrial Equipment Health Score Distribution")
plt.xlabel("Health Score (0-100)")
plt.ylabel("Number of Equipment Records")

plt.xlim(0, 100)
plt.tight_layout()

plt.savefig(
    os.path.join(
        RESULTS_DIR,
        "health_score_distribution.png"
    )
)

plt.show()

# ==========================================
# STEP 15: GENERATE CATEGORY GRAPH
# ==========================================

category_order = [
    "Healthy",
    "Good",
    "Warning",
    "Poor",
    "Critical"
]

plt.figure(figsize=(9, 5))

sns.countplot(
    data=health_results,
    x="Health Category",
    order=category_order
)

plt.title("Equipment Health Category Distribution")
plt.xlabel("Health Category")
plt.ylabel("Number of Equipment Records")

plt.tight_layout()

plt.savefig(
    os.path.join(
        RESULTS_DIR,
        "health_category_distribution.png"
    )
)

plt.show()

# ==========================================
# STEP 16: FINAL SUMMARY
# ==========================================

print("\n========== HEALTH SCORING SUMMARY ==========")

print(
    "Average Health Score:",
    round(health_results["Health Score"].mean(), 2)
)

print(
    "Minimum Health Score:",
    round(health_results["Health Score"].min(), 2)
)

print(
    "Maximum Health Score:",
    round(health_results["Health Score"].max(), 2)
)

print("\nHealth score results saved successfully!")

print("\n========== HEALTH SCORING COMPLETED ==========")
