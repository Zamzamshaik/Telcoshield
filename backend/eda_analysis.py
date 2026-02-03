"""
📊 TelcoShield - EDA Pipeline for Efficient Features
🧹 For preprocessed dataset: focus on numeric and categorical features
📁 Saves plots under docs/eda_results/plots/
"""

import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# ================================
# STEP 0: CONFIGURATION
# ================================
raw_file = "data/preprocessed_dataset.csv"
output_dir = Path("docs/eda_results")
plots_numeric_dir = output_dir / "plots" / "numeric"
plots_categorical_dir = output_dir / "plots" / "categorical"
output_dir.mkdir(parents=True, exist_ok=True)
plots_numeric_dir.mkdir(parents=True, exist_ok=True)
plots_categorical_dir.mkdir(parents=True, exist_ok=True)

# ================================
# STEP 1: LOAD PREPROCESSED DATA
# ================================
df = pd.read_csv(raw_file)
print(f"✅ Loaded dataset: {len(df):,} records | {len(df.columns)} columns")

# ================================
# STEP 2: SELECT EFFICIENT FEATURES
# ================================
# Assuming numeric features that are efficient for analysis
numeric_features = [
    'call_duration_sec', 'daily_call_count', 'daily_sms_count',
    'data_usage_mb', 'recharge_amount_inr', 'location_changes', 'account_age_days'
]

# Categorical features to visualize
categorical_features = ['call_type', 'call_direction', 'device_type_encoded']

# ================================
# STEP 3: NUMERIC FEATURES PLOTS
# ================================
print("\n📊 Generating numeric feature plots (histogram + boxplot)...")
for feature in numeric_features:
    if feature in df.columns:
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        
        # Histogram
        sns.histplot(df[feature], kde=False, bins=30, color="skyblue", ax=axes[0])
        axes[0].set_title(f"{feature} Histogram")
        
        # Boxplot
        sns.boxplot(x=df[feature], color="lightgreen", ax=axes[1])
        axes[1].set_title(f"{feature} Boxplot")
        
        plt.tight_layout()
        save_path = plots_numeric_dir / f"{feature}.png"
        plt.savefig(save_path)
        plt.close()
        print(f"✅ Saved numeric plot for {feature} → {save_path}")

# ================================
# STEP 4: CATEGORICAL FEATURES PLOTS
# ================================
print("\n📊 Generating categorical feature plots (countplots)...")
for feature in categorical_features:
    if feature in df.columns:
        plt.figure(figsize=(6,4))
        sns.countplot(x=df[feature], palette="Set2")
        plt.title(f"{feature} Countplot")
        plt.xticks(rotation=45)
        plt.tight_layout()
        
        save_path = plots_categorical_dir / f"{feature}.png"
        plt.savefig(save_path)
        plt.close()
        print(f"✅ Saved categorical plot for {feature} → {save_path}")

# ================================
# STEP 5: SAVE FEATURE SUMMARY CSV
# ================================
summary_dict = {}

# Numeric features stats
for feature in numeric_features:
    if feature in df.columns:
        summary_dict[feature] = {
            "mean": df[feature].mean(),
            "median": df[feature].median(),
            "min": df[feature].min(),
            "max": df[feature].max(),
            "std": df[feature].std()
        }

# Convert to DataFrame and save
summary_df = pd.DataFrame(summary_dict).T
summary_csv_path = output_dir / "feature_efficiency_summary.csv"
summary_df.to_csv(summary_csv_path, float_format="%.3f")
print(f"\n✅ Feature efficiency summary saved → {summary_csv_path}")

print("\n✅ EDA complete! All plots and summary stored in docs/eda_results/")
