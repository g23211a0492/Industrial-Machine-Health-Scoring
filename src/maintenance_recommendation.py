
import os
import json
import pandas as pd

from sklearn.model_selection import train_test_split

# ==========================================
# STEP 1: DEFINE PATHS
# ==========================================

DATA_PATH = "datasets/ai4i2020.csv"
RESULTS_DIR = "results"
MODELS_DIR = "models"

os.makedirs(RESULTS_DIR, exist_ok=True)

print("\n========== MAINTENANCE RECOMMENDATION SYSTEM ==========")

# ==========================================
# STEP 2: LOAD DATA
# ==========================================

df = pd.read_csv(DATA_PATH)

health_results = pd.read_csv(
    os.path.join(
        RESULTS_DIR,
        "equipment_health_scores.csv"
    )
)

with open(
    os.path.join(MODELS_DIR, "optimal_threshold.json"),
    "r"
) as file:
    failure_threshold = json.load(file)["threshold"]

print("\nDataset and health score results loaded successfully!")

# ==========================================
# STEP 3: RECREATE NORMAL TRAINING DATA
# ==========================================

features = [
    "Type",
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]"
]

X = df[features].copy()
y = df["Machine failure"].copy()

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Use only normal training records
X_normal = X_train[y_train == 0]

print("\nNormal training records:", len(X_normal))

# ==========================================
# STEP 4: CALCULATE NORMAL OPERATING RANGES
# ==========================================

sensor_columns = {
    "Air Temperature [K]": "Air temperature [K]",
    "Process Temperature [K]": "Process temperature [K]",
    "Rotational Speed [rpm]": "Rotational speed [rpm]",
    "Torque [Nm]": "Torque [Nm]",
    "Tool Wear [min]": "Tool wear [min]"
}

normal_ranges = {}

for display_name, column in sensor_columns.items():

    lower_limit = X_normal[column].quantile(0.05)
    upper_limit = X_normal[column].quantile(0.95)

    normal_ranges[display_name] = {
        "lower": float(lower_limit),
        "upper": float(upper_limit)
    }

print("\nNormal sensor reference ranges calculated.")

# ==========================================
# STEP 5: DEFINE RECOMMENDATION FUNCTION
# ==========================================

def generate_recommendations(row):

    recommendations = []

    failure_probability = row["Failure Probability (%)"]
    anomaly_severity = row["Anomaly Severity (%)"]
    health_score = row["Health Score"]

    # --------------------------------------
    # A. FAILURE RISK
    # --------------------------------------

    if failure_probability >= failure_threshold * 100:

        recommendations.append(
            "High predicted failure risk: "
            "prioritize engineering inspection."
        )

    # --------------------------------------
    # B. ANOMALY SEVERITY
    # --------------------------------------

    if anomaly_severity >= 70:

        recommendations.append(
            "Highly unusual operating behaviour: "
            "investigate the sensor readings and operating conditions."
        )

    elif anomaly_severity >= 40:

        recommendations.append(
            "Unusual operating behaviour: "
            "monitor the equipment closely."
        )

    # --------------------------------------
    # C. HEALTH CATEGORY
    # --------------------------------------

    if row["Health Category"] == "Critical":

        recommendations.append(
            "Critical health category: "
            "urgent engineering assessment is recommended."
        )

    elif row["Health Category"] == "Poor":

        recommendations.append(
            "Poor health category: "
            "prioritize maintenance inspection."
        )

    elif row["Health Category"] == "Warning":

        recommendations.append(
            "Warning health category: "
            "schedule an equipment inspection."
        )

    # --------------------------------------
    # D. SENSOR CONDITION CHECKS
    # --------------------------------------

    for display_name, column in sensor_columns.items():

        value = row[display_name]

        lower = normal_ranges[display_name]["lower"]
        upper = normal_ranges[display_name]["upper"]

        if value > upper:

            if display_name == "Air Temperature [K]":

                recommendations.append(
                    "Air temperature is unusually high: "
                    "inspect cooling and surrounding conditions."
                )

            elif display_name == "Process Temperature [K]":

                recommendations.append(
                    "Process temperature is unusually high: "
                    "inspect thermal management and cooling."
                )

            elif display_name == "Rotational Speed [rpm]":

                recommendations.append(
                    "Rotational speed is unusually high: "
                    "inspect motor and drive operating conditions."
                )

            elif display_name == "Torque [Nm]":

                recommendations.append(
                    "Torque is unusually high: "
                    "inspect mechanical load and transmission."
                )

            elif display_name == "Tool Wear [min]":

                recommendations.append(
                    "Tool wear is unusually high: "
                    "inspect tool condition and consider replacement."
                )

        elif value < lower:

            if display_name == "Air Temperature [K]":

                recommendations.append(
                    "Air temperature is unusually low: "
                    "check environmental and sensor conditions."
                )

            elif display_name == "Process Temperature [K]":

                recommendations.append(
                    "Process temperature is unusually low: "
                    "check process and temperature sensor conditions."
                )

            elif display_name == "Rotational Speed [rpm]":

                recommendations.append(
                    "Rotational speed is unusually low: "
                    "inspect motor operation and load conditions."
                )

            elif display_name == "Torque [Nm]":

                recommendations.append(
                    "Torque is unusually low: "
                    "check load and transmission conditions."
                )

            elif display_name == "Tool Wear [min]":

                recommendations.append(
                    "Tool wear reading is unusually low: "
                    "verify tool usage and sensor records."
                )

    # --------------------------------------
    # E. FINAL RECOMMENDATION
    # --------------------------------------

    if not recommendations:

        recommendations.append(
            "No major warning identified: "
            "continue routine monitoring."
        )

    # Remove duplicate messages while preserving order
    recommendations = list(dict.fromkeys(recommendations))

    return " | ".join(recommendations)


# ==========================================
# STEP 6: GENERATE RECOMMENDATIONS
# ==========================================

health_results["Maintenance Recommendation"] = (
    health_results.apply(
        generate_recommendations,
        axis=1
    )
)

print("\nMaintenance recommendations generated!")

# ==========================================
# STEP 7: ASSIGN MAINTENANCE PRIORITY
# ==========================================

def assign_priority(row):

    if (
        row["Health Category"] == "Critical"
        or row["Failure Probability (%)"] >= 70
    ):
        return "Urgent"

    elif (
        row["Health Category"] == "Poor"
        or row["Failure Probability (%)"] >= failure_threshold * 100
        or row["Anomaly Severity (%)"] >= 70
    ):
        return "High"

    elif (
        row["Health Category"] == "Warning"
        or row["Anomaly Severity (%)"] >= 40
    ):
        return "Medium"

    else:
        return "Routine"


health_results["Maintenance Priority"] = (
    health_results.apply(
        assign_priority,
        axis=1
    )
)

# ==========================================
# STEP 8: SAVE RESULTS
# ==========================================

output_path = os.path.join(
    RESULTS_DIR,
    "maintenance_recommendations.csv"
)

health_results.to_csv(
    output_path,
    index=False
)

print("\nMaintenance recommendation file saved!")

# ==========================================
# STEP 9: DISPLAY SAMPLE RESULTS
# ==========================================

print("\n========== SAMPLE MAINTENANCE RECOMMENDATIONS ==========")

print(
    health_results[
        [
            "UDI",
            "Health Score",
            "Health Category",
            "Failure Probability (%)",
            "Anomaly Severity (%)",
            "Maintenance Priority",
            "Maintenance Recommendation"
        ]
    ].head(10).to_string(index=False)
)

# ==========================================
# STEP 10: DISPLAY PRIORITY DISTRIBUTION
# ==========================================

print("\n========== MAINTENANCE PRIORITY DISTRIBUTION ==========")

print(
    health_results["Maintenance Priority"].value_counts()
)

# ==========================================
# STEP 11: DISPLAY NORMAL REFERENCE RANGES
# ==========================================

print("\n========== NORMAL SENSOR REFERENCE RANGES ==========")

for sensor, limits in normal_ranges.items():

    print(
        f"{sensor}: "
        f"{limits['lower']:.2f} to {limits['upper']:.2f}"
    )

# ==========================================
# STEP 12: COMPLETION
# ==========================================

print("\nMaintenance recommendations generated for:")

print(len(health_results), "equipment records")

print("\nOutput file:", output_path)

print("\n========== MAINTENANCE RECOMMENDATION SYSTEM COMPLETED ==========")
