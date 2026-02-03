import pandas as pd
import numpy as np
import random
from datetime import datetime, timedelta
import os

# ===============================
# RAW TELECOM CDR DATASET GENERATOR
# ===============================

np.random.seed(42)
random.seed(42)

TOTAL_RECORDS = 70000   # You can change to 60000 / 75000
DAYS_BACK = 60

print("=" * 80)
print("📡 GENERATING RAW TELECOM CDR DATASET")
print("📌 IMEI = 15 DIGITS | NO LABELS | RAW DATA")
print("=" * 80)

# -------------------------------
# Helper Functions
# -------------------------------

def generate_imei():
    """Generate 15-digit IMEI number (numeric only)"""
    return random.randint(10**14, (10**15) - 1)

def generate_phone_number(indian=True):
    if indian:
        return "+91" + ''.join(str(random.randint(0, 9)) for _ in range(10))
    else:
        return random.choice(['+1', '+44', '+971', '+65']) + ''.join(
            str(random.randint(0, 9)) for _ in range(10)
        )

def generate_datetime():
    base = datetime.now() - timedelta(days=DAYS_BACK)
    return base + timedelta(
        days=random.randint(0, DAYS_BACK),
        hours=random.randint(0, 23),
        minutes=random.randint(0, 59),
        seconds=random.randint(0, 59)
    )

# -------------------------------
# Generate RAW CDR Records
# -------------------------------

records = []

for i in range(TOTAL_RECORDS):

    dt = generate_datetime()

    # Hidden behaviour (no column stored)
    behaviour = random.choices(
        ['normal', 'suspicious'],
        weights=[0.65, 0.35]
    )[0]

    if behaviour == 'normal':
        call_duration = int(np.random.normal(180, 60))
        daily_calls = int(np.random.poisson(10))
        daily_sms = int(np.random.poisson(6))
        data_usage = int(np.random.normal(900, 400))
        recharge = random.choice([99, 149, 199, 299, 399])
        location_changes = int(np.random.poisson(4))
        destination = generate_phone_number(True)
    else:
        call_duration = random.choice([5, 10, 15, 1800, 3600, 7200])
        daily_calls = random.randint(40, 250)
        daily_sms = random.randint(30, 300)
        data_usage = random.choice([5, 10, 20, 15000, 25000])
        recharge = random.choice([10, 25, 50, 5000, 10000])
        location_changes = random.randint(15, 80)
        destination = generate_phone_number(False)

    record = {
        "cdr_id": f"CDR{str(i+1).zfill(8)}",
        "user_id": f"SIM{random.randint(100000, 999999)}",
        "imei": generate_imei(),  # 15-digit numeric
        "call_date": dt.strftime("%Y-%m-%d"),
        "call_time": dt.strftime("%H:%M:%S"),
        "call_duration_sec": call_duration,
        "call_type": random.choice(["Voice", "SMS", "Data"]),
        "call_direction": random.choice(["Outgoing", "Incoming"]),
        "destination_number": destination,
        "daily_call_count": daily_calls,
        "daily_sms_count": daily_sms,
        "data_usage_mb": data_usage,
        "recharge_amount_inr": recharge,
        "location_changes": location_changes,
        "account_age_days": random.randint(1, 2000)
    }

    records.append(record)

# -------------------------------
# Create DataFrame
# -------------------------------

df = pd.DataFrame(records)

# -------------------------------
# Introduce REAL-WORLD DATA ISSUES
# -------------------------------

# Missing values (4%)
for col in ["call_duration_sec", "data_usage_mb", "location_changes"]:
    idx = np.random.choice(df.index, int(0.04 * len(df)), replace=False)
    df.loc[idx, col] = np.nan

# Duplicate records (1.5%)
duplicates = df.sample(frac=0.015, random_state=42)
df = pd.concat([df, duplicates], ignore_index=True)

# Shuffle
df = df.sample(frac=1, random_state=42).reset_index(drop=True)

# -------------------------------
# Save Dataset
# -------------------------------

os.makedirs("data", exist_ok=True)
output_path = "data/generate_raw_dataset.csv"
df.to_csv(output_path, index=False)

print("✅ RAW TELECOM DATASET GENERATED SUCCESSFULLY")
print(f"📁 File Path : {output_path}")
print(f"📊 Records  : {len(df):,}")
print(f"📋 Columns  : {len(df.columns)}")
print("=" * 80)
