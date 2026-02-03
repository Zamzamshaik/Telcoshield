from src.predict import bulk_predict

print("="*60)
print("📦 BULK FRAUD PREDICTION")
print("="*60)

input_path = "data/feature_engineereing.csv"

output_path = bulk_predict(input_path)

print("✅ Bulk prediction completed")
print(f"📁 Output saved at: {output_path}")
