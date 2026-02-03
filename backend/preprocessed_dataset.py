"""
📡 TelcoShield - TELECOM  DATA PREPROCESSING PIPELINE
🧹 Cleans raw dataset: handles missing values, duplicates, outliers, categorical fixes
⚠️ NO scaling, NO feature engineering - numeric values positive
"""

import pandas as pd
import numpy as np
import os
from sklearn.preprocessing import LabelEncoder
import warnings

warnings.filterwarnings('ignore')

print("=" * 100)
print("🧹 TELCOSHIELD - TELECOM CDR DATA PREPROCESSING PIPELINE (BASIC CLEAN)")
print("=" * 100)
print()

# ================================
# STEP 1: LOAD RAW DATA
# ================================
raw_file = "data/generate_raw_dataset.csv"

print("📂 STEP 1: Loading Raw Data...")
try:
    df = pd.read_csv(raw_file)
    print(f"✅ Loaded raw dataset: {len(df):,} records | {len(df.columns)} columns")
except FileNotFoundError:
    print("❌ ERROR: Raw dataset not found!")
    exit(1)

print("\n📋 Initial Dataset Info:")
print(df.info())
print("\n📊 First 5 rows:")
print(df.head())

# ================================
# STEP 2: HANDLE MISSING VALUES
# ================================
print("\n" + "="*100)
print("🔧 STEP 2: Handling Missing Values")
print("-"*100)

# Numeric columns
numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
for col in numeric_cols:
    missing_count = df[col].isnull().sum()
    if missing_count > 0:
        median_val = df[col].median()
        df[col].fillna(median_val, inplace=True)
        print(f"   ✅ {col}: Filled {missing_count:,} missing values with median ({median_val})")

# Categorical columns
categorical_cols = ['call_type', 'call_direction', 'device_type', 'destination_number']
for col in categorical_cols:
    if col in df.columns:
        missing_count = df[col].isnull().sum()
        if missing_count > 0:
            mode_val = df[col].mode()[0]
            df[col].fillna(mode_val, inplace=True)
            print(f"   ✅ {col}: Filled {missing_count:,} missing values with mode ({mode_val})")

print(f"✅ Total missing values after filling: {df.isnull().sum().sum()}")

# ================================
# STEP 3: REMOVE DUPLICATES
# ================================
print("\n" + "="*100)
print("🔧 STEP 3: Removing Duplicate Records")
print("-"*100)

duplicates_before = df.duplicated().sum()
print(f"Duplicates BEFORE removal: {duplicates_before:,}")

df = df.drop_duplicates().reset_index(drop=True)

duplicates_after = df.duplicated().sum()
print(f"Duplicates AFTER removal: {duplicates_after}")
print(f"✅ Removed {duplicates_before - duplicates_after:,} duplicate records")
print(f"✅ Records remaining: {len(df):,}")

# ================================
# STEP 4: HANDLE OUTLIERS
# ================================
print("\n" + "="*100)
print("🔧 STEP 4: Handling Outliers (Capping method - NO negatives)")
print("-"*100)

# Define caps for numeric features
caps = {
    'call_duration_sec': {'min': 0, 'max': 3600},
    'daily_call_count': {'min': 0, 'max': 100},
    'daily_sms_count': {'min': 0, 'max': 150},
    'data_usage_mb': {'min': 0, 'max': 50000},
    'recharge_amount_inr': {'min': 0, 'max': 10000},
    'location_changes': {'min': 0, 'max': 100},
    'account_age_days': {'min': 1, 'max': 3650}
}

for col, limits in caps.items():
    if col in df.columns:
        df[col] = df[col].clip(lower=limits['min'], upper=limits['max'])

print("✅ All numeric values are within valid positive ranges.")

# ================================
# STEP 5: FORMAT FIXES
# ================================
print("\n" + "="*100)
print("🔧 STEP 5: Fixing Format Inconsistencies")
print("-"*100)

device_mapping = {
    'android': 'Android', 'ANDROID': 'Android', 'Andriod': 'Android', 'andriod': 'Android',
    'ios': 'iOS', 'IOS': 'iOS', 'iphone': 'iOS', 'Iphone': 'iOS',
    'feature': 'Feature', 'FEATURE': 'Feature', 'Feture': 'Feature', 'feture': 'Feature'
}

if 'device_type' in df.columns:
    df['device_type'] = df['device_type'].replace(device_mapping)
    print(f"✅ Device types standardized: {df['device_type'].value_counts().to_dict()}")

# Ensure numeric columns remain numeric
for col in numeric_cols:
    if col in df.columns:
        df[col] = pd.to_numeric(df[col], errors='coerce')
        df[col].fillna(0, inplace=True)

# ================================
# STEP 6: ENCODE CATEGORICAL VARIABLES
# ================================
print("\n" + "="*100)
print("🔧 STEP 6: Encode Categorical Variables")
print("-"*100)

if 'device_type' in df.columns:
    le = LabelEncoder()
    df['device_type_encoded'] = le.fit_transform(df['device_type'])
    mapping = dict(zip(le.classes_, le.transform(le.classes_)))
    print(f"✅ Device type encoded: {mapping}")

# ================================
# STEP 7: FINAL VERIFICATION
# ================================
print("\n" + "="*100)
print("🔍 STEP 7: Verification")
print("-"*100)

negative_values = (df.select_dtypes(include=[np.number]) < 0).sum().sum()
print(f"Total negative values found: {negative_values}")
assert negative_values == 0, "❌ There are negative values remaining!"

# ================================
# STEP 8: SAVE CLEANED DATA
# ================================
print("\n" + "="*100)
print("💾 STEP 8: Saving Preprocessed Dataset")
print("-"*100)

os.makedirs("data", exist_ok=True)
output_file = "data/preprocessed_dataset.csv"
df.to_csv(output_file, index=False, float_format="%.6f")

print(f"✅ Preprocessed dataset saved at: {output_file}")
print(f"📊 Total records: {len(df):,}")
print(f"📋 Total features: {len(df.columns)}")
print("="*100)
print("✅ PREPROCESSING COMPLETE - READY FOR FEATURE ENGINEERING")
print("="*100)
