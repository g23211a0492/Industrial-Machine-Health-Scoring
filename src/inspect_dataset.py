
import pandas as pd
import os

# -----------------------------------------
# STEP 1: Define the dataset file path
# -----------------------------------------

DATA_PATH = os.path.join("datasets", "ai4i2020.csv")

# -----------------------------------------
# STEP 2: Check whether dataset exists
# -----------------------------------------

print("\n========== DATASET INSPECTION ==========")

if not os.path.exists(DATA_PATH):
    print("\nERROR: Dataset file not found!")
    print("Please place ai4i2020.csv inside the datasets folder.")
    raise SystemExit

# -----------------------------------------
# STEP 3: Load the dataset
# -----------------------------------------

df = pd.read_csv(DATA_PATH)

print("\nDataset loaded successfully!")

# -----------------------------------------
# STEP 4: Display dataset dimensions
# -----------------------------------------

print("\n1. DATASET SHAPE")
print("Number of rows and columns:", df.shape)
print("Total records:", df.shape[0])
print("Total columns:", df.shape[1])

# -----------------------------------------
# STEP 5: Display column names
# -----------------------------------------

print("\n2. COLUMN NAMES")
for column in df.columns:
    print(column)

# -----------------------------------------
# STEP 6: Display first five records
# -----------------------------------------

print("\n3. FIRST FIVE RECORDS")
print(df.head())

# -----------------------------------------
# STEP 7: Display data types
# -----------------------------------------

print("\n4. DATA TYPES")
print(df.dtypes)

# -----------------------------------------
# STEP 8: Check missing values
# -----------------------------------------

print("\n5. MISSING VALUES")
print(df.isnull().sum())

print("\nTotal missing values:", df.isnull().sum().sum())

# -----------------------------------------
# STEP 9: Statistical summary
# -----------------------------------------

print("\n6. STATISTICAL SUMMARY")
print(df.describe())

# -----------------------------------------
# STEP 10: Machine failure distribution
# -----------------------------------------

print("\n7. MACHINE FAILURE DISTRIBUTION")
print(df["Machine failure"].value_counts())

print("\nFailure percentage:")
print(df["Machine failure"].value_counts(normalize=True) * 100)

# -----------------------------------------
# STEP 11: Failure mode distribution
# -----------------------------------------

failure_modes = ["TWF", "HDF", "PWF", "OSF", "RNF"]

print("\n8. FAILURE MODE DISTRIBUTION")

for mode in failure_modes:
    print(f"\n{mode}:")
    print(df[mode].value_counts())

# -----------------------------------------
# STEP 12: Inspection completed
# -----------------------------------------

print("\n========== DATASET INSPECTION COMPLETED ==========")
