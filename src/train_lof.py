import pandas as pd
import os
import joblib
from sklearn.neighbors import LocalOutlierFactor

print("=" * 80)
print("🚀 TRAINING LOCAL OUTLIER FACTOR (LOF)")
print("=" * 80)

# ================================
# LOAD TRAINING DATA (56,000)
# ================================
data_path = "data/train_data.csv"
df = pd.read_csv(data_path)

print(f"✅ Loaded training data: {df.shape}")

X = df.values  # no labels, pure unsupervised

# ================================
# TRAIN LOF MODEL
# ================================
lof = LocalOutlierFactor(
    n_neighbors=20,
    contamination=0.05,
    novelty=True   # IMPORTANT for prediction later
)

lof.fit(X)

print("✅ LOF training completed")

# ================================
# SAVE MODEL
# ================================
os.makedirs("ml_models", exist_ok=True)
model_path = "ml_models/lof_model.pkl"
joblib.dump(lof, model_path)

print(f"📦 Model saved at: {model_path}")
print("=" * 80)
