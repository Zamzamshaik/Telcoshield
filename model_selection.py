import joblib

results = {
    "IsolationForest": 627,
    "LOF": 669,
    "OneClassSVM": 671
}

best_model_name = min(results, key=results.get)
print("Best Model Selected:", best_model_name)

if best_model_name == "IsolationForest":
    best_model = joblib.load("ml_models/isolation_forest.pkl")

elif best_model_name == "LOF":
    best_model = joblib.load("ml_models/lof_model.pkl")

else:
    best_model = joblib.load("ml_models/ocsvm_model.pkl")

joblib.dump(best_model, "ml_models/best_model.pkl")

print("Best model frozen as ml_models/best_model.pkl")
