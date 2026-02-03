"""
📊 TelcoShield - FEATURE SELECTION (FINAL)
✅ Unsupervised learning
✅ No fraud label
✅ No IDs
✅ One single output for model training
"""

import pandas as pd
import os

print("=" * 100)
print("📊 TELCOSHIELD - FEATURE SELECTION")
print("=" * 100)

# ==============================
# STEP 1: LOAD FEATURE-ENGINEERED DATA
# ==============================
INPUT_PATH = "data/feature_engineereing.csv"

df = pd.read_csv(INPUT_PATH)
print(f"✅ Loaded FE data: {df.shape}")

# ==============================
# STEP 2: DROP NON-BEHAVIORAL / ID COLUMNS (if present)
# ==============================
id_like_columns = [
    "user_id",
    "phone_number",
    "mobile_number",
    "imei",
    "destination_number",
    "timestamp"
]

df = df.drop(columns=[c for c in id_like_columns if c in df.columns], errors="ignore")

# ==============================
# STEP 3: KEEP ONLY NUMERIC FEATURES
# (Important for Isolation Forest etc.)
# ==============================
df = df.select_dtypes(include=["number"])

print(f"✅ Selected numeric behavioral features: {df.shape[1]}")

# ==============================
# STEP 4: FINAL SAFETY CHECK
# ==============================
assert df.isnull().sum().sum() == 0, "❌ Null values found!"
assert (df < 0).sum().sum() == 0, "❌ Negative values found!"

# ==============================
# STEP 5: SAVE SELECTED FEATURES
# ==============================
os.makedirs("data", exist_ok=True)

OUTPUT_PATH = "data/selected_features.csv"
df.to_csv(OUTPUT_PATH, index=False, float_format="%.6f")

print(f"📁 Selected features saved at: {OUTPUT_PATH}")
print("📋 Final feature list:")
print(list(df.columns))

print("=" * 100)
print("✅ FEATURE SELECTION COMPLETE – READY FOR MODEL TRAINING")
print("=" * 100)
