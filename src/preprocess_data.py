
import os
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer

# ==========================================
# STEP 1: DEFINE FILE PATHS
# ==========================================

DATA_PATH = os.path.join("datasets", "ai4i2020.csv")
RESULTS_DIR = "results"
MODELS_DIR = "models"

os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)

print("\n========== DATA PREPROCESSING STARTED ==========")

# ==========================================
# STEP 2: LOAD DATASET
# ==========================================

if not os.path.exists(DATA_PATH):
    print("ERROR: Dataset not found!")
    raise SystemExit

df = pd.read_csv(DATA_PATH)

print("\nDataset loaded successfully!")
print("Original dataset shape:", df.shape)

# ==========================================
# STEP 3: SELECT INPUT FEATURES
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

print("\nSelected input features:")
print(X.columns.tolist())

print("\nPrediction target:", target)

# ==========================================
# STEP 4: CHECK MISSING VALUES
# ==========================================

print("\nMissing values:")
print(X.isnull().sum())

if X.isnull().sum().sum() > 0:
    print("ERROR: Missing values detected. Handle them before training.")
    raise SystemExit

# ==========================================
# STEP 5: IDENTIFY FEATURE TYPES
# ==========================================

categorical_features = ["Type"]

numerical_features = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]"
]

# ==========================================
# STEP 6: CREATE PREPROCESSING PIPELINE
# ==========================================

preprocessor = ColumnTransformer(
    transformers=[
        (
            "numerical",
            StandardScaler(),
            numerical_features
        ),
        (
            "categorical",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_features
        )
    ]
)

print("\nPreprocessing pipeline created.")

# ==========================================
# STEP 7: SPLIT DATASET
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining and testing split completed.")

print("Training records:", len(X_train))
print("Testing records:", len(X_test))

# ==========================================
# STEP 8: SCALE AND ENCODE FEATURES
# ==========================================

X_train_processed = preprocessor.fit_transform(X_train)

X_test_processed = preprocessor.transform(X_test)

print("\nFeature scaling completed.")
print("Categorical encoding completed.")

# ==========================================
# STEP 9: CONVERT TO DATAFRAMES
# ==========================================

feature_names = preprocessor.get_feature_names_out()

X_train_df = pd.DataFrame(
    X_train_processed,
    columns=feature_names,
    index=X_train.index
)

X_test_df = pd.DataFrame(
    X_test_processed,
    columns=feature_names,
    index=X_test.index
)

# ==========================================
# STEP 10: SAVE PROCESSED DATA
# ==========================================

X_train_df.to_csv(
    os.path.join(RESULTS_DIR, "X_train.csv"),
    index=False
)

X_test_df.to_csv(
    os.path.join(RESULTS_DIR, "X_test.csv"),
    index=False
)

y_train.to_csv(
    os.path.join(RESULTS_DIR, "y_train.csv"),
    index=False
)

y_test.to_csv(
    os.path.join(RESULTS_DIR, "y_test.csv"),
    index=False
)

# ==========================================
# STEP 11: SAVE PREPROCESSOR
# ==========================================

joblib.dump(
    preprocessor,
    os.path.join(MODELS_DIR, "preprocessor.pkl")
)

# ==========================================
# STEP 12: DISPLAY FINAL INFORMATION
# ==========================================

print("\n========== FINAL PREPROCESSING RESULTS ==========")

print("Training features:", X_train_df.shape)
print("Testing features:", X_test_df.shape)

print("\nTraining target distribution:")
print(y_train.value_counts())

print("\nTesting target distribution:")
print(y_test.value_counts())

print("\nProcessed feature names:")
print(feature_names.tolist())

print("\nAll processed files saved successfully!")

print("\n========== DATA PREPROCESSING COMPLETED ==========")
