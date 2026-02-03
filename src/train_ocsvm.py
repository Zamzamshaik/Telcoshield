import pandas as pd
import os
import joblib
from sklearn.svm import OneClassSVM

print("=" * 80)
print("🚀 TRAINING ONE-CLASS SVM")
print("=" * 80)

# ================================
# LOAD TRAINING DATA (56,000)
# ================================
data_path = "data/train_data.csv"
df = pd.read_csv(data_path)

print(f"✅ Loaded training data: {df.shape}")

X = df.values  # unsupervised

# ================================
# TRAIN OCSVM MODEL
# ================================
ocsvm = OneClassSVM(
    kernel="rbf",
    gamma="scale",
    nu=0.05
)

ocsvm.fit(X)

print("✅ One-Class SVM training completed")

# ================================
# SAVE MODEL
# ================================
os.makedirs("ml_models", exist_ok=True)
model_path = "ml_models/ocsvm_model.pkl"
joblib.dump(ocsvm, model_path)

print(f"📦 Model saved at: {model_path}")
print("=" * 80)
