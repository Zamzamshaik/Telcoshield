"""
📡 TelcoShield - FEATURE ENGINEERING PIPELINE
✅ No negative values
✅ No exponential scaling
✅ No fraud label
✅ Safe for UNSUPERVISED / SEMI-SUPERVISED MODELS
"""

import pandas as pd
import numpy as np
import os

print("=" * 100)
print("🧠 TELCOSHIELD - FEATURE ENGINEERING (SAFE & FINAL)")
print("=" * 100)

# =========================
# STEP 1: LOAD DATA
# =========================
INPUT_PATH = "data/preprocessed_dataset.csv"
OUTPUT_PATH = "data/feature_engineereing.csv"

df = pd.read_csv(INPUT_PATH)
print(f"✅ Loaded preprocessed data: {df.shape}")

# =========================
# STEP 2: FEATURE ENGINEERING
# =========================

# 1️⃣ Average call duration (minutes)
if "call_duration_sec" in df.columns:
    df["avg_call_duration_min"] = df["call_duration_sec"] / (df["daily_call_count"] + 1)

# 2️⃣ Activity rate (calls + sms + data usage)
df["activity_rate"] = (
    df["daily_call_count"] +
    df["daily_sms_count"] +
    (df["data_usage_mb"] / 100)
)

# 3️⃣ Recharge intensity
df["recharge_intensity"] = df["recharge_amount_inr"] / (df["account_age_days"] + 1)

# 4️⃣ Mobility score
df["mobility_score"] = df["location_changes"] / (df["account_age_days"] + 1)

# 5️⃣ Data-call ratio
df["data_call_ratio"] = df["data_usage_mb"] / (df["daily_call_count"] + 1)

# 6️⃣ New account flag
df["new_account_flag"] = (df["account_age_days"] < 90).astype(int)

# =========================
# STEP 3: CLEANUP
# =========================

df.replace([np.inf, -np.inf], 0, inplace=True)
df.fillna(0, inplace=True)

# Keep only numeric columns (important for Isolation Forest)
df = df.select_dtypes(include=[np.number])

# =========================
# STEP 4: SAVE
# =========================
os.makedirs("data", exist_ok=True)
df.to_csv(OUTPUT_PATH, index=False, float_format="%.6f")

print("✅ Feature Engineering COMPLETE")
print(f"📁 Saved to: {OUTPUT_PATH}")
print(f"📊 Final shape: {df.shape}")
print("=" * 100)
