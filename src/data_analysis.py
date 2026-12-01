
import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ==========================================
# 1. PROJECT PATHS
# ==========================================

DATA_PATH = os.path.join("datasets", "ai4i2020.csv")
RESULTS_DIR = "results"

os.makedirs(RESULTS_DIR, exist_ok=True)

# ==========================================
# 2. LOAD DATASET
# ==========================================

print("\n========== INDUSTRIAL EQUIPMENT DATA ANALYSIS ==========")

if not os.path.exists(DATA_PATH):
    print("ERROR: Dataset not found!")
    print("Check whether ai4i2020.csv is inside datasets folder.")
    raise SystemExit

df = pd.read_csv(DATA_PATH)

print("\nDataset loaded successfully!")
print("Dataset shape:", df.shape)

# ==========================================
# 3. SELECT IMPORTANT FEATURES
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

analysis_df = df[features + [target]].copy()

print("\nSelected Features:")
print(features)

print("\nPrediction Target:")
print(target)

# ==========================================
# 4. BASIC DATA ANALYSIS
# ==========================================

print("\n========== BASIC DATA ANALYSIS ==========")

print("\nDataset Information:")
print(analysis_df.info())

print("\nStatistical Summary:")
print(analysis_df.describe())

print("\nMachine Failure Counts:")
print(analysis_df[target].value_counts())

# ==========================================
# 5. MACHINE FAILURE DISTRIBUTION
# ==========================================

plt.figure(figsize=(7, 5))

sns.countplot(
    data=analysis_df,
    x=target
)

plt.title("Machine Failure Distribution")
plt.xlabel("Machine Failure (0 = Normal, 1 = Failure)")
plt.ylabel("Number of Records")

plt.tight_layout()
plt.savefig(
    os.path.join(RESULTS_DIR, "failure_distribution.png")
)
plt.show()

# ==========================================
# 6. SENSOR FEATURE DISTRIBUTIONS
# ==========================================

numeric_features = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]"
]

for feature in numeric_features:

    plt.figure(figsize=(7, 5))

    sns.histplot(
        data=analysis_df,
        x=feature,
        kde=True
    )

    plt.title(f"Distribution of {feature}")
    plt.xlabel(feature)
    plt.ylabel("Frequency")

    plt.tight_layout()

    filename = feature.replace(" ", "_").replace("[", "").replace("]", "")
    plt.savefig(
        os.path.join(RESULTS_DIR, filename + ".png")
    )

    plt.show()

# ==========================================
# 7. SENSOR READINGS VS MACHINE FAILURE
# ==========================================

for feature in numeric_features:

    plt.figure(figsize=(7, 5))

    sns.boxplot(
        data=analysis_df,
        x=target,
        y=feature
    )

    plt.title(f"{feature} vs Machine Failure")
    plt.xlabel("Machine Failure (0 = Normal, 1 = Failure)")
    plt.ylabel(feature)

    plt.tight_layout()

    filename = feature.replace(" ", "_").replace("[", "").replace("]", "")
    plt.savefig(
        os.path.join(RESULTS_DIR, filename + "_vs_failure.png")
    )

    plt.show()

# ==========================================
# 8. CORRELATION ANALYSIS
# ==========================================

correlation = analysis_df[
    numeric_features + [target]
].corr()

plt.figure(figsize=(10, 7))

sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Correlation Between Sensor Features and Machine Failure")
plt.tight_layout()

plt.savefig(
    os.path.join(RESULTS_DIR, "correlation_heatmap.png")
)

plt.show()

print("\nCorrelation with Machine Failure:")
print(correlation[target].sort_values(ascending=False))

# ==========================================
# 9. MACHINE TYPE FAILURE ANALYSIS
# ==========================================

type_failure = analysis_df.groupby("Type")[target].agg(
    ["count", "sum", "mean"]
)

type_failure["failure_percentage"] = (
    type_failure["mean"] * 100
)

print("\n========== FAILURE ANALYSIS BY MACHINE TYPE ==========")
print(type_failure)

# ==========================================
# 10. SAVE ANALYSIS DATA
# ==========================================

analysis_df.to_csv(
    os.path.join(RESULTS_DIR, "selected_features.csv"),
    index=False
)

print("\nAnalysis completed successfully!")
print("Graphs and analysis data saved inside the results folder.")

print("\n========== EDA COMPLETED ==========")
