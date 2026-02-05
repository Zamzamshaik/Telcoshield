import joblib

model = joblib.load("Telcoshield/ml_models/isolation_forest.pkl")
print(model.feature_names_in_)
