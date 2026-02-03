def bulk_predict(input_csv, output_csv="data/bulk_predictions.csv"):
    import pandas as pd
    import joblib
    import os

    model = joblib.load("ml_models/isolation_forest.pkl")

    df = pd.read_csv(input_csv)

    TRAIN_FEATURES = [
        "call_duration_sec",
        "daily_call_count",
        "daily_sms_count",
        "data_usage_mb",
        "recharge_amount_inr",
        "location_changes",
        "account_age_days",
        "avg_call_duration_min",
        "activity_rate",
        "recharge_intensity",
        "mobility_score",
        "data_call_ratio",
        "new_account_flag"
    ]

    missing = [col for col in TRAIN_FEATURES if col not in df.columns]
    if missing:
        raise ValueError(f"❌ Missing columns in input CSV: {missing}")

    df_model = df[TRAIN_FEATURES].copy()

    predictions = model.predict(df_model)
    scores = model.decision_function(df_model)

    df["Prediction"] = predictions
    df["Label"] = df["Prediction"].apply(lambda x: "Fraud" if x == -1 else "Not Fraud")
    df["Fraud_Score"] = (-scores * 100).clip(0, 100)

    os.makedirs("data", exist_ok=True)
    df.to_csv(output_csv, index=False)

    print(f"✅ Bulk prediction saved at: {output_csv}")
    return output_csv
