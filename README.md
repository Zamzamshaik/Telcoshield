# TelcoShield — Telecom Fraud & Anomaly Detection (Unsupervised ML)

TelcoShield is a telecom fraud/anomaly detection project built using **unsupervised / semi-supervised machine learning**.  
It detects suspicious SIM/user behavior using **Isolation Forest** and provides an **interactive Streamlit dashboard** for:

✅ Single-user fraud check (manual input)  
✅ Bulk fraud detection (CSV upload)  
✅ Download fraud & non-fraud user lists  
✅ Visual insights + threshold tuning  

---

## 📌 Problem Statement
Telecom fraud often happens without labeled fraud examples in real-world data.  
So this project uses **anomaly detection models** to learn normal behavior patterns and flag abnormal usage as fraud.

---

## 🚀 Features
### ✅ 1) Single User Prediction
User enters key behavior inputs (like call activity, recharge behavior, mobility).  
Model returns:

- **Fraud / Not Fraud**
- **Fraud Score (%)**
- **Risk level**
- Optional **Alert indicator** (visual warning)

### ✅ 2) Bulk User Prediction
Upload a CSV file (multiple users).  
System outputs:

- Total users analyzed
- Fraud count + Normal count
- Download buttons:
  - `fraud_users.csv`
  - `normal_users.csv`

### ✅ 3) Dashboard + Analytics
- Threshold slider (user adjustable)
- Fraud score distribution graph (histogram)
- Summary cards (Fraud %, Total, Normal)

---

## 🧠 Model Used (Unsupervised)
This project trains and compares:
- **Isolation Forest** ✅ (final/best deployed)
- Local Outlier Factor (optional)
- One-Class SVM (optional)

