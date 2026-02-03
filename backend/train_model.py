import pandas as pd
from sklearn.model_selection import train_test_split
import os

print("=" * 80)
print("📊 TELCOSHIELD - DATA SPLITTING (UNSUPERVISED)")
print("=" * 80)

# ================================
# STEP 1: LOAD FEATURE-SELECTED DATA
# ================================
INPUT_PATH = "data/selected_features.csv"

df = pd.read_csv(INPUT_PATH)
print(f"✅ Loaded dataset shape: {df.shape}")

# ================================
# STEP 2: RANDOM SPLIT (NO LABELS)
# ================================
X_train, X_test = train_test_split(
    df,
    test_size=0.2,
    random_state=42,
    shuffle=True
)

print(f"📌 Train shape: {X_train.shape}")
print(f"📌 Test shape : {X_test.shape}")

# ================================
# STEP 3: SAVE SPLIT DATA
# ================================
os.makedirs("data", exist_ok=True)

X_train.to_csv("data/train_data.csv", index=False)
X_test.to_csv("data/test_data.csv", index=False)

print("✅ Data splitting completed")
print("📂 Saved:")
print("   → data/train_data.csv")
print("   → data/test_data.csv")
print("=" * 80)
