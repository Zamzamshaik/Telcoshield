import sklearn
print("✅ scikit-learn version used for training:", sklearn.__version__)
import pandas as pd
import joblib
from sklearn.ensemble import IsolationForest
from pathlib import Path

# =============================
# BASE PATH
# =============================
BASE_DIR = Path(__file__).resolve().parent.parent

# =============================
# FILE PATHS
# =============================
TRAIN_DATA_PATH = BASE_DIR / "data" / "train_data.csv"
MODEL_SAVE_PATH = BASE_DIR / "ml_models" / "isolation_forest.pkl"

# =============================
# LOAD TRAINING DATA
# =============================
df = pd.read_csv(TRAIN_DATA_PATH)

print("✅ Loaded training data:", df.shape)

# (Unsupervised → no labels)
# If fraud column exists, remove it safely
if "fraud" in df.columns:
    df = df.drop(columns=["fraud"])

# =============================
# TRAIN ISOLATION FOREST
# =============================
iso_forest = IsolationForest(
    n_estimators=200,
    contamination=0.05,
    random_state=42,
    n_jobs=-1
)

iso_forest.fit(df)

# =============================
# SAVE MODEL
# =============================
joblib.dump(iso_forest, MODEL_SAVE_PATH)

print("✅ Isolation Forest training completed")
print(f"📦 Model saved at: {MODEL_SAVE_PATH}")
