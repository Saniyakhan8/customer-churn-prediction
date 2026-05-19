import streamlit as st
import pandas as pd
import numpy as np
import joblib
import time

# ==========================================
# PAGE CONFIG
# ==========================================

st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="wide"
)

# ==========================================
# LOAD MODEL FILES
# ==========================================

model = joblib.load("churn_model.pkl")
scaler = joblib.load("scaler.pkl")
features = joblib.load("features.pkl")

# ==========================================
# CUSTOM CSS
# ==========================================

st.markdown("""
<style>

/* MAIN BACKGROUND */
.stApp {
    background: linear-gradient(
        135deg,
        #ff9a9e 0%,
        #fad0c4 20%,
        #fbc2eb 40%,
        #a18cd1 60%,
        #84fab0 80%,
        #8fd3f4 100%
    );
    background-size: 400% 400%;
    animation: gradientBG 15s ease infinite;
}

/* ANIMATED BACKGROUND */
@keyframes gradientBG {
    0% {
        background-position: 0% 50%;
    }
    50% {
        background-position: 100% 50%;
    }
    100% {
        background-position: 0% 50%;
    }
}

/* TITLE */
.title {
    text-align: center;
    font-size: 52px;
    font-weight: bold;
    color: white;
    animation: fadeIn 2s ease-in-out;
    text-shadow: 2px 2px 8px black;
}

/* SUBTITLE */
.subtitle {
    text-align: center;
    font-size: 22px;
    color: white;
    margin-bottom: 30px;
    text-shadow: 1px 1px 5px black;
}

/* CARDS */
.card {
    background: rgba(255,255,255,0.2);
    backdrop-filter: blur(10px);
    padding: 25px;
    border-radius: 20px;
    text-align: center;
    color: white;
    box-shadow: 0px 4px 20px rgba(0,0,0,0.2);
    transition: 0.4s;
}

.card:hover {
    transform: scale(1.05);
}

/* INPUT LABELS */
label {
    color: white !important;
    font-weight: bold;
}

/* INPUT BOXES */
.stSelectbox div[data-baseweb="select"],
.stNumberInput input,
.stSlider {
    border-radius: 10px !important;
}

/* BUTTON */
.stButton>button {
    width: 100%;
    height: 3.5em;
    border-radius: 15px;
    border: none;
    background: linear-gradient(to right, #ff512f, #dd2476);
    color: white;
    font-size: 22px;
    font-weight: bold;
    transition: 0.4s;
}

.stButton>button:hover {
    transform: scale(1.05);
    background: linear-gradient(to right, #dd2476, #ff512f);
}

/* SECTION HEADINGS */
h3 {
    color: white;
}

/* FOOTER */
.footer {
    text-align:center;
    color:white;
    font-size:16px;
    margin-top:30px;
    text-shadow:1px 1px 3px black;
}

/* FADE ANIMATION */
@keyframes fadeIn {
    from {
        opacity:0;
        transform:translateY(-20px);
    }
    to {
        opacity:1;
        transform:translateY(0px);
    }
}

</style>
""", unsafe_allow_html=True)

# ==========================================
# HEADER
# ==========================================

st.markdown("""
<div class='title'>
📊 Customer Churn Prediction Dashboard
</div>
""", unsafe_allow_html=True)

st.markdown("""
<div class='subtitle'>

</div>
""", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ==========================================
# DASHBOARD CARDS
# ==========================================

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("""
    <div class='card'>
        <h2>👥 Total Customers</h2>
        <h1>7043</h1>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown("""
    <div class='card'>
        <h2>🎯 Model Accuracy</h2>
        <h1>85%</h1>
    </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown("""
    <div class='card'>
        <h2>🤖 Prediction Model</h2>
        <h1>Random Forest</h1>
    </div>
    """, unsafe_allow_html=True)

st.markdown("<br><br>", unsafe_allow_html=True)

# ==========================================
# INPUT SECTION
# ==========================================

st.markdown("## 📝 Enter Customer Details")

left_col, right_col = st.columns(2)

with left_col:

    gender = st.selectbox(
        "Gender",
        ["Male", "Female"]
    )

    senior = st.selectbox(
        "Senior Citizen",
        [0, 1]
    )

    partner = st.selectbox(
        "Partner",
        ["Yes", "No"]
    )

    dependents = st.selectbox(
        "Dependents",
        ["Yes", "No"]
    )

    tenure = st.slider(
        "Tenure",
        0,
        100,
        12
    )

with right_col:

    monthly_charges = st.number_input(
        "Monthly Charges",
        min_value=0.0,
        value=50.0
    )

    total_charges = st.number_input(
        "Total Charges",
        min_value=0.0,
        value=500.0
    )

    contract = st.selectbox(
        "Contract",
        ["Month-to-month", "One year", "Two year"]
    )

    internet_service = st.selectbox(
        "Internet Service",
        ["DSL", "Fiber optic", "No"]
    )

    payment_method = st.selectbox(
        "Payment Method",
        [
            "Electronic check",
            "Mailed check",
            "Bank transfer (automatic)",
            "Credit card (automatic)"
        ]
    )

st.markdown("<br>", unsafe_allow_html=True)

# ==========================================
# PREDICTION BUTTON
# ==========================================

if st.button("🚀 Predict Churn"):

    with st.spinner("Analyzing Customer Data..."):
        time.sleep(2)

    # Create dataframe
    input_data = pd.DataFrame(
        np.zeros((1, len(features))),
        columns=features
    )

    # Numerical
    input_data["SeniorCitizen"] = senior
    input_data["tenure"] = tenure
    input_data["MonthlyCharges"] = monthly_charges
    input_data["TotalCharges"] = total_charges

    # Encoding
    if "gender_Male" in input_data.columns:
        input_data["gender_Male"] = 1 if gender == "Male" else 0

    if "Partner_Yes" in input_data.columns:
        input_data["Partner_Yes"] = 1 if partner == "Yes" else 0

    if "Dependents_Yes" in input_data.columns:
        input_data["Dependents_Yes"] = 1 if dependents == "Yes" else 0

    if contract == "One year":
        if "Contract_One year" in input_data.columns:
            input_data["Contract_One year"] = 1

    elif contract == "Two year":
        if "Contract_Two year" in input_data.columns:
            input_data["Contract_Two year"] = 1

    if internet_service == "Fiber optic":
        if "InternetService_Fiber optic" in input_data.columns:
            input_data["InternetService_Fiber optic"] = 1

    elif internet_service == "No":
        if "InternetService_No" in input_data.columns:
            input_data["InternetService_No"] = 1

    if payment_method == "Mailed check":
        if "PaymentMethod_Mailed check" in input_data.columns:
            input_data["PaymentMethod_Mailed check"] = 1

    elif payment_method == "Bank transfer (automatic)":
        if "PaymentMethod_Bank transfer (automatic)" in input_data.columns:
            input_data["PaymentMethod_Bank transfer (automatic)"] = 1

    elif payment_method == "Credit card (automatic)":
        if "PaymentMethod_Credit card (automatic)" in input_data.columns:
            input_data["PaymentMethod_Credit card (automatic)"] = 1

    # Scale
    scaled_data = scaler.transform(input_data)

    # Predict
    prediction = model.predict(scaled_data)

    probability = model.predict_proba(scaled_data)

    churn_probability = probability[0][1]

    st.markdown("---")

    # ==========================================
    # RESULT
    # ==========================================

    if prediction[0] == 1:

        st.error(
            f"❌ Customer is likely to CHURN\n\n"
            f"📉 Churn Probability: {churn_probability:.2f}"
        )

        st.progress(int(churn_probability * 100))

    else:

        st.success(
            f"✅ Customer will NOT churn\n\n"
            f"📈 Churn Probability: {churn_probability:.2f}"
        )

        st.progress(int((1 - churn_probability) * 100))

        st.balloons()

    st.info(
        f"ℹ️ Prediction Result → "
        f"{'Churn' if prediction[0] == 1 else 'Not Churn'}"
    )

# ==========================================
# FOOTER
# ==========================================

st.markdown("""
<div class='footer'>

</div>
""", unsafe_allow_html=True)