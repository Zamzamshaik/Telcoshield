from src.predict import predict_single_user

print("=" * 60)
print("🔍 TESTING SINGLE USER FRAUD PREDICTION")
print("=" * 60)

single_user = {
    "avg_call_duration_min": 9.0,
    "daily_call_count": 130,
    "location_changes": 45,
    "recharge_intensity": 0.9,
    "mobility_score": 75
}

prediction, fraud_score = predict_single_user(single_user)

print("Prediction :", prediction)
print("Fraud Score:", fraud_score, "%")
