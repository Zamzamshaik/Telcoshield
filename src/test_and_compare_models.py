import pandas as pd
import joblib

print("=" * 80)
print("🔍 TESTING & COMPARING ANOMALY MODELS")
print("=" * 80)

# ==========================
# LOAD TEST DATA (14,000)
# ==========================
test_path = "data/test_data.csv"
df_test = pd.read_csv(test_path)
X_test = df_test.values

print(f"✅ Loaded test data: {df_test.shape}")

# ==========================
# LOAD MODELS
# ==========================
iso = joblib.load("ml_models/isolation_forest.pkl")
lof = joblib.load("ml_models/lof_model.pkl")
ocsvm = joblib.load("ml_models/ocsvm_model.pkl")

# ==========================
# PREDICTIONS
# ==========================
iso_pred = iso.predict(X_test)
lof_pred = lof.predict(X_test)
ocsvm_pred = ocsvm.predict(X_test)

# ==========================
# COUNT RESULTS
# ==========================
def count_results(pred, model_name):
    fraud = (pred == -1).sum()
    normal = (pred == 1).sum()
    print(f"\n📌 {model_name}")
    print(f"Fraud     : {fraud}")
    print(f"Not Fraud : {normal}")

count_results(iso_pred, "Isolation Forest")
count_results(lof_pred, "Local Outlier Factor")
count_results(ocsvm_pred, "One-Class SVM")

print("\n✅ Model comparison completed")
print("=" * 80)
