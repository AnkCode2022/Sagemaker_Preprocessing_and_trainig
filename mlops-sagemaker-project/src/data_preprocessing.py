# import pandas as pd
# from sklearn.model_selection import train_test_split
# import os

# print("Reading dataset")

# df = pd.read_csv("/opt/ml/processing/input/students_placement.csv")

# X = df[["cgpa", "iq", "profile_score"]]
# y = df["placed"]

# X_train, X_test, y_train, y_test = train_test_split(
#     X, y, test_size=0.2, random_state=42
# )

# train = pd.concat([X_train, y_train], axis=1)
# test = pd.concat([X_test, y_test], axis=1)

# os.makedirs("/opt/ml/processing/train", exist_ok=True)
# os.makedirs("/opt/ml/processing/test", exist_ok=True)

# train.to_csv("/opt/ml/processing/train/train.csv", index=False)
# test.to_csv("/opt/ml/processing/test/test.csv", index=False)

# print("Preprocessing completed")


import pandas as pd
from sklearn.model_selection import train_test_split
import os


print("Starting preprocessing job...")

# -----------------------------
# Read dataset from processing input
# -----------------------------

input_file = "/opt/ml/processing/input/students_placement.csv"

print("Reading dataset from:", input_file)

df = pd.read_csv(input_file)

print("Dataset shape:", df.shape)

# -----------------------------
# Select features and target
# -----------------------------

features = ["cgpa", "iq", "profile_score"]
target = "placed"

X = df[features]
y = df[target]

# -----------------------------
# Train Test Split
# -----------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# -----------------------------
# IMPORTANT FOR XGBOOST
# label must be first column
# -----------------------------

train_df = pd.concat([y_train, X_train], axis=1)
test_df = pd.concat([y_test, X_test], axis=1)

# -----------------------------
# Create processing output dirs
# -----------------------------

train_dir = "/opt/ml/processing/train"
test_dir = "/opt/ml/processing/test"

os.makedirs(train_dir, exist_ok=True)
os.makedirs(test_dir, exist_ok=True)

# -----------------------------
# Save CSV files
# No header for XGBoost built-in container
# -----------------------------

train_path = os.path.join(train_dir, "train.csv")
test_path = os.path.join(test_dir, "test.csv")

train_df.to_csv(train_path, index=False, header=False)
test_df.to_csv(test_path, index=False, header=False)

print("Train file saved to:", train_path)
print("Test file saved to:", test_path)

print("Preprocessing completed successfully")