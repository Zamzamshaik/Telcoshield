# app.py
# TELCOSHIELD — Telecom Fraud Detection with Anomaly Detection (Streamlit)
# ✅ Home page buttons (NOT sidebar nav)
# ✅ Single user (only 5 inputs)
# ✅ Bulk upload (CSV) + download Fraud/Not-Fraud CSVs
# ✅ Threshold slider in sidebar
# ✅ Beep + red alert for high risk
# ✅ Works even if uploaded CSV has only the 5 input columns
# ✅ Uses your Isolation Forest model if present: ml_models/isolation_forest.pkl

import os
import io
import base64
import numpy as np
import pandas as pd
import joblib
import streamlit as st
import matplotlib.pyplot as plt

# -------------------------
# CONFIG
# -------------------------
st.set_page_config(page_title="TELCOSHIELD", page_icon="🛡️", layout="wide")

MODEL_PATH = os.path.join("ml_models", "isolation_forest.pkl")

# EXACT feature list used during training (must match your training script)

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
    "new_account_flag",
]


# The only inputs you want on the Single User page
USER_FEATURES = [
    "avg_call_duration_min",
    "daily_call_count",
    "location_changes",
    "recharge_intensity",
    "mobility_score",
    "data_usage_mb",
]

# Safe defaults for missing features (used when user provides only 5)
DEFAULTS = {
    "daily_sms_count": 10,
    "recharge_amount_inr": 299,
    "account_age_days": 365,
    "data_call_ratio": 0.5,
    "new_account_flag": 0,
}


# -------------------------
# UI THEME (No image required)
# -------------------------
st.markdown(
    """
<style>
.stApp {
  background: radial-gradient(circle at 15% 10%, rgba(0, 190, 180, 0.18) 0%, rgba(0,0,0,0) 35%),
              radial-gradient(circle at 85% 20%, rgba(255, 170, 0, 0.16) 0%, rgba(0,0,0,0) 40%),
              linear-gradient(180deg, #08101d 0%, #0b1730 55%, #08101d 100%);
  color: #e8edf7;
}

/* big title center */
.main-title {
  text-align: center;
  font-size: 56px;
  font-weight: 900;
  letter-spacing: 1.5px;
  margin-top: 4px;
  margin-bottom: 0px;
  color: #ffffff;
}
.sub-title {
  text-align: center;
  font-size: 20px;
  font-weight: 650;
  margin-top: 6px;
  margin-bottom: 18px;
  color: rgba(255,255,255,0.82);
}

/* cards */
.card {
  background: rgba(255,255,255,0.06);
  border: 1px solid rgba(255,255,255,0.12);
  border-radius: 18px;
  padding: 18px 18px;
  box-shadow: 0 10px 22px rgba(0,0,0,0.25);
}

/* normal buttons in pages */
.stButton>button {
  background: rgba(255,255,255,0.08) !important;
  color: #e8edf7 !important;
  border: 1px solid rgba(255,255,255,0.18) !important;
  border-radius: 12px !important;
  padding: 10px 16px !important;
  font-weight: 800 !important;
}
.stButton>button:hover {
  background: rgba(255,255,255,0.12) !important;
  border: 1px solid rgba(255,255,255,0.28) !important;
}

/* HOME NAV BUTTONS — different color */
div[data-testid="column"] .homebtn > button {
  background: linear-gradient(90deg, #00bfb3 0%, #00a3ff 100%) !important;
  border: 0px !important;
  color: #001018 !important;
  width: 100% !important;
  padding: 14px 16px !important;
  border-radius: 16px !important;
  font-size: 16px !important;
  font-weight: 900 !important;
  box-shadow: 0 10px 22px rgba(0,0,0,0.25) !important;
}
div[data-testid="column"] .homebtn > button:hover {
  filter: brightness(1.05);
}

/* inputs */
.stTextInput input, .stNumberInput input {
  background: rgba(255,255,255,0.06) !important;
  color: #e8edf7 !important;
  border: 1px solid rgba(255,255,255,0.18) !important;
  border-radius: 12px !important;
}

/* uploader */
section[data-testid="stFileUploaderDropzone"] {
  background: rgba(255,255,255,0.05) !important;
  border: 1px dashed rgba(255,255,255,0.25) !important;
  border-radius: 16px !important;
}

/* alerts */
.badge {
  display:inline-block;
  padding: 6px 12px;
  border-radius: 999px;
  font-weight: 900;
  font-size: 14px;
}
.badge-green { background: rgba(0,190,120,0.18); border: 1px solid rgba(0,190,120,0.35); color: #bfffe3; }
.badge-red { background: rgba(255,80,80,0.16); border: 1px solid rgba(255,80,80,0.35); color: #ffd1d1; }

hr {
  border: none;
  border-top: 1px solid rgba(255,255,255,0.12);
  margin: 14px 0px;
}
</style>
""",
    unsafe_allow_html=True,
)

# Title
st.markdown('<div class="main-title">TELCOSHIELD</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="sub-title">Telecom Fraud Detection with Anomaly Detection</div>',
    unsafe_allow_html=True,
)

# -------------------------
# SIDEBAR SETTINGS (Threshold stays here)
# -------------------------
with st.sidebar:
    st.markdown("### ⚙️ Settings")
    threshold = st.slider(
        "Fraud Threshold (0–100)",
        min_value=0,
        max_value=100,
        value=50,
        help="Higher threshold = fewer users marked Fraud. Recommended 65–80 for demo.",
    )
    st.caption("✅ Threshold is applied to **Fraud Score** shown in Single & Bulk pages.")

# -------------------------
# Helpers
# -------------------------
@st.cache_resource
def load_model():
    if os.path.exists(MODEL_PATH):
        return joblib.load(MODEL_PATH)
    return None

model = load_model()

def score_to_percent(score: float) -> float:
    """
    IsolationForest: decision_function => higher is more normal.
    We'll convert to anomaly percent (0-100), bounded and stable.
    """
    anomaly = -float(score)  # higher anomaly => more fraud-like
    # stable mapping to 0..100 (no crazy >100)
    pct = 100.0 * (1.0 / (1.0 + np.exp(-3.0 * anomaly)))  # sigmoid
    return float(np.clip(pct, 0, 100))

def make_full_row_from_5(user_input: dict) -> pd.DataFrame:
    avg_min = float(user_input["avg_call_duration_min"])
    calls = float(user_input["daily_call_count"])
    loc = float(user_input["location_changes"])
    rech_int = float(user_input["recharge_intensity"])
    mob = float(user_input["mobility_score"])
    data_mb = float(user_input["data_usage_mb"])

    row = dict(DEFAULTS)

    # direct features
    row["avg_call_duration_min"] = avg_min
    row["daily_call_count"] = calls
    row["location_changes"] = loc
    row["recharge_intensity"] = rech_int
    row["mobility_score"] = mob
    row["data_usage_mb"] = data_mb

    # derived features (used during training)
    row["call_duration_sec"] = avg_min * 60
    row["activity_rate"] = calls + row["daily_sms_count"] + (data_mb / 100)
    row["data_call_ratio"] = data_mb / max(calls, 1)
    row["new_account_flag"] = 1 if row["account_age_days"] < 90 else 0

    df = pd.DataFrame([row])
    return df[TRAIN_FEATURES].copy()


def bulk_prepare_df(uploaded_df: pd.DataFrame) -> pd.DataFrame:
    """
    Accepts:
    - Full training columns already present, OR
    - Only the 5 user columns, OR
    - A mix (we fill missing).
    Returns df_model in TRAIN_FEATURES order.
    """
    df = uploaded_df.copy()

    # if it has the 5 user cols, we can build full features
    has_user_cols = all(c in df.columns for c in USER_FEATURES)

    # ensure all needed columns exist
    for col in TRAIN_FEATURES:
        if col not in df.columns:
            if col in DEFAULTS:
                df[col] = DEFAULTS[col]
            else:
                df[col] = 0

    # if user cols exist, override important ones + recompute derived safely
    if has_user_cols:
        df["avg_call_duration_min"] = pd.to_numeric(df["avg_call_duration_min"], errors="coerce").fillna(0)
        df["daily_call_count"] = pd.to_numeric(df["daily_call_count"], errors="coerce").fillna(0)
        df["location_changes"] = pd.to_numeric(df["location_changes"], errors="coerce").fillna(0)
        df["recharge_intensity"] = pd.to_numeric(df["recharge_intensity"], errors="coerce").fillna(0)
        df["mobility_score"] = pd.to_numeric(df["mobility_score"], errors="coerce").fillna(0)

        # derived
        df["call_duration_sec"] = df["avg_call_duration_min"] * 60.0
        df["activity_rate"] = (
            pd.to_numeric(df["daily_call_count"], errors="coerce").fillna(0)
            + pd.to_numeric(df["daily_sms_count"], errors="coerce").fillna(DEFAULTS["daily_sms_count"])
            + (pd.to_numeric(df["data_usage_mb"], errors="coerce").fillna(DEFAULTS["data_usage_mb"]) / 100.0)
        )

    # keep numeric & clean
    df_model = df[TRAIN_FEATURES].copy()
    df_model = df_model.apply(pd.to_numeric, errors="coerce").fillna(0)
    df_model.replace([np.inf, -np.inf], 0, inplace=True)
    return df_model

def play_beep():
    """
    Simple beep using a tiny embedded wav (browser audio).
    No external files needed.
    """
    # A very small base64 beep wav
    beep_b64 = (
        "UklGRiQAAABXQVZFZm10IBAAAAABAAEAESsAACJWAAACABAAZGF0YQAAAAA="
    )
    audio_bytes = base64.b64decode(beep_b64)
    st.audio(audio_bytes, format="audio/wav")

# -------------------------
# Navigation state
# -------------------------
st.session_state.setdefault("page", "Home")

# -------------------------
# HOME PAGE
# -------------------------
if st.session_state.page == "Home":
    st.markdown(
        """
<div class="card">
<b>Welcome!</b> Choose what you want to do:
<ul>
<li><b>Single User Check</b> → enter only 6 behaviour inputs and get Fraud/Not Fraud + score</li>
<li><b>Bulk User Check</b> → upload CSV and download Fraud & Not-Fraud files</li>
<li><b>Settings</b> → keep threshold in sidebar (already available)</li>
</ul>
</div>
""",
        unsafe_allow_html=True,
    )

    st.write("")
    c1, c2, c3 = st.columns(3)

    with c1:
        st.markdown('<div class="homebtn">', unsafe_allow_html=True)
        if st.button("🔍 Single User Check"):
            st.session_state.page = "Single"
            st.rerun()
        st.markdown("</div>", unsafe_allow_html=True)

    with c2:
        st.markdown('<div class="homebtn">', unsafe_allow_html=True)
        if st.button("📦 Bulk User Check"):
            st.session_state.page = "Bulk"
            st.rerun()
        st.markdown("</div>", unsafe_allow_html=True)

    with c3:
        st.markdown('<div class="homebtn">', unsafe_allow_html=True)
        if st.button("⚙️ Threshold / Info"):
            st.session_state.page = "Settings"
            st.rerun()
        st.markdown("</div>", unsafe_allow_html=True)

    st.write("")
    st.markdown(
        f"""
<div class="card">
<b>Model status:</b> {"✅ Loaded (Isolation Forest)" if model is not None else "⚠️ Model not found — place it in <code>ml_models/isolation_forest.pkl</code>"}<br/>
<b>Current threshold:</b> <code>{threshold}</code> / 100
</div>
""",
        unsafe_allow_html=True,
    )

# -------------------------
# SETTINGS PAGE
# -------------------------
elif st.session_state.page == "Settings":
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown("### ℹ️ Model & Threshold Info")
    st.write(
        "The Threshold value is used to decide whether a SIM activity is fraudulent or non fraudulent.If the anomaly score exceeds the threshold, the SIM is marked as Fraud otherwise, it is marked as Normal"
    )
    st.markdown(
        f"""
- **Threshold** = `{threshold}` (Fraud Score ≥ threshold → Fraud)  
- **Fraud Score** is computed from Isolation Forest anomaly score (converted to 0–100).
"""
    )
    st.write("---")
    if st.button("⬅️ Back to Home"):
        st.session_state.page = "Home"
        st.rerun()
    st.markdown("</div>", unsafe_allow_html=True)

# -------------------------
# SINGLE USER PAGE
# -------------------------
elif st.session_state.page == "Single":
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown("### 🔍 Single User Check (Only 5 Inputs)")
    st.caption("Tip: enter any values — you’ll get output instantly. Fraud happens when score crosses threshold.")

    colA, colB = st.columns(2)
    with colA:
        avg_call_duration_min = st.number_input("Avg Call Duration (minutes)", min_value=0.0, value=2.5, step=0.1)
        daily_call_count = st.number_input("Daily Call Count", min_value=0.0, value=35.0, step=1.0)
        location_changes = st.number_input("Location Changes", min_value=0.0, value=12.0, step=1.0)

    with colB:
        recharge_intensity = st.number_input("Recharge Intensity", min_value=0.0, value=1.2, step=0.1)
        mobility_score = st.number_input("Mobility Score (0–100)", min_value=0.0, max_value=100.0, value=45.0, step=1.0)
        data_usage_mb = st.number_input("Daily Data Usage (MB)", min_value=0.0, value=500.0, step=50.0)


    st.write("")
    do_predict = st.button("🚀 Predict Fraud Status")

    if st.button("⬅️ Back to Home"):
        st.session_state.page = "Home"
        st.rerun()

    if do_predict:
        if model is None:
            st.error("Model not found. Put it here: ml_models/isolation_forest.pkl")
        else:
            user_input = {
                "avg_call_duration_min": avg_call_duration_min,
                "daily_call_count": daily_call_count,
                "location_changes": location_changes,
                "recharge_intensity": recharge_intensity,
                "mobility_score": mobility_score,
                "data_usage_mb": data_usage_mb,
                }
            df_model = make_full_row_from_5(user_input)
            score = model.decision_function(df_model)[0]
            fraud_score = score_to_percent(score)
            label = "Fraud" if fraud_score >= threshold else "Not Fraud"


            st.write("---")
            if label == "Fraud":
                st.markdown('<span class="badge badge-red">🚨 FRAUD DETECTED</span>', unsafe_allow_html=True)
                st.warning(f"High risk detected. Fraud Score = **{fraud_score:.2f}%**  (Threshold = {threshold})")
                play_beep()
            else:
                st.markdown('<span class="badge badge-green">✅ NOT FRAUD</span>', unsafe_allow_html=True)
                st.success(f"Low risk. Fraud Score = **{fraud_score:.2f}%**  (Threshold = {threshold})")

            # show compact explanation
            st.markdown("#### Why this result?")
            st.write(
                "The model checks if the behaviour looks *anomalous* compared to normal telecom patterns."
            )
            st.markdown(
                f"""
- Avg Call Duration: `{avg_call_duration_min}`
- Daily Calls: `{daily_call_count}`
- Location Changes: `{location_changes}`
- Recharge Intensity: `{recharge_intensity}`
- Mobility Score: `{mobility_score}`
"""
            )

            # downloadable single report (CSV)
            report = pd.DataFrame([{
                **user_input,
                "Fraud_Score(0-100)": round(fraud_score, 2),
                "Threshold": threshold,
                "Label": label
            }])
            csv_bytes = report.to_csv(index=False).encode("utf-8")
            st.download_button(
                "⬇️ Download Single Report (CSV)",
                data=csv_bytes,
                file_name="single_user_report.csv",
                mime="text/csv"
            )

    st.markdown("</div>", unsafe_allow_html=True)

# -------------------------
# BULK PAGE
# -------------------------
elif st.session_state.page == "Bulk":
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown("### 📦 Bulk User Check (CSV Upload)")
    st.caption("CSV can contain only the 5 columns OR your full feature columns. We will auto-fill missing safely.")

    uploaded = st.file_uploader("Upload CSV", type=["csv"])

    col1, col2 = st.columns([1, 1])
    with col1:
        if st.button("⬅️ Back to Home"):
            st.session_state.page = "Home"
            st.rerun()

    if uploaded is not None:
        if model is None:
            st.error("Model not found. Put it here: ml_models/isolation_forest.pkl")
        else:
            df = pd.read_csv(uploaded)
            st.write("✅ Uploaded rows:", len(df))
            st.write("✅ Uploaded columns:", list(df.columns))

            # Prepare model DF
            df_model = bulk_prepare_df(df)

            # Predict
            scores = model.decision_function(df_model)
            fraud_scores = np.array([score_to_percent(s) for s in scores])
            labels = np.where(fraud_scores >= threshold, "Fraud", "Not Fraud")

            out = df.copy()
            out["Fraud_Score"] = np.round(fraud_scores, 2)
            out["Label"] = labels

            fraud_df = out[out["Label"] == "Fraud"].copy()
            normal_df = out[out["Label"] == "Not Fraud"].copy()

            st.write("---")
            cA, cB, cC = st.columns(3)
            cA.metric("Total Users", f"{len(out):,}")
            cB.metric("Fraud", f"{len(fraud_df):,}")
            cC.metric("Not Fraud", f"{len(normal_df):,}")

            # ALERT
            if len(fraud_df) > 0:
                st.markdown('<span class="badge badge-red">🚨 Fraud users found</span>', unsafe_allow_html=True)
                play_beep()
            else:
                st.markdown('<span class="badge badge-green">✅ No fraud users at current threshold</span>', unsafe_allow_html=True)

            # Histogram
            st.markdown("#### Fraud Score Distribution")
            fig = plt.figure()
            plt.hist(out["Fraud_Score"].values, bins=30)
            plt.xlabel("Fraud Score (0–100)")
            plt.ylabel("Count")
            st.pyplot(fig, clear_figure=True)

            # Preview table
            st.markdown("#### Preview (Top 20)")
            st.dataframe(out.sort_values("Fraud_Score", ascending=False).head(20), use_container_width=True)

            # Downloads
            fraud_bytes = fraud_df.to_csv(index=False).encode("utf-8")
            normal_bytes = normal_df.to_csv(index=False).encode("utf-8")
            all_bytes = out.to_csv(index=False).encode("utf-8")

            d1, d2, d3 = st.columns(3)
            with d1:
                st.download_button(
                    "⬇️ Download FRAUD Users CSV",
                    data=fraud_bytes,
                    file_name="fraud_users.csv",
                    mime="text/csv"
                )
            with d2:
                st.download_button(
                    "⬇️ Download NOT-FRAUD Users CSV",
                    data=normal_bytes,
                    file_name="not_fraud_users.csv",
                    mime="text/csv"
                )
            with d3:
                st.download_button(
                    "⬇️ Download ALL Predictions CSV",
                    data=all_bytes,
                    file_name="bulk_predictions.csv",
                    mime="text/csv"
                )

    st.markdown("</div>", unsafe_allow_html=True)

