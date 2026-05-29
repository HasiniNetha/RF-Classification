import streamlit as st
import pandas as pd
import joblib
import os

st.set_page_config(
    page_title="Customer Churn Predictor",
    page_icon="📊",
    layout="wide"
)

st.title("📊 Telecom Customer Churn Prediction")

st.markdown(
"""
Predict whether a customer
is likely to leave the service.
"""
)

if not os.path.exists(
    "model/random_forest_model.pkl"
):
    st.error(
        "Train model first using train_model.py"
    )
    st.stop()

model = joblib.load(
    "model/random_forest_model.pkl"
)

encoders = joblib.load(
    "model/encoders.pkl"
)

st.sidebar.header("Customer Details")

tenure = st.sidebar.slider(
    "Tenure",
    0,
    72,
    24
)

monthly = st.sidebar.number_input(
    "Monthly Charges",
    0.0,
    200.0,
    70.0
)

total = st.sidebar.number_input(
    "Total Charges",
    0.0,
    10000.0,
    1500.0
)

contract = st.sidebar.selectbox(
    "Contract",
    [
        "Month-to-month",
        "One year",
        "Two year"
    ]
)

internet = st.sidebar.selectbox(
    "Internet Service",
    [
        "DSL",
        "Fiber optic",
        "No"
    ]
)

if st.button(
    "Predict Churn Risk",
    use_container_width=True
):

    row = {
        "gender":"Male",
        "SeniorCitizen":0,
        "Partner":"Yes",
        "Dependents":"No",
        "tenure":tenure,
        "PhoneService":"Yes",
        "MultipleLines":"No",
        "InternetService":internet,
        "OnlineSecurity":"No",
        "OnlineBackup":"No",
        "DeviceProtection":"No",
        "TechSupport":"No",
        "StreamingTV":"No",
        "StreamingMovies":"No",
        "Contract":contract,
        "PaperlessBilling":"Yes",
        "PaymentMethod":"Electronic check",
        "MonthlyCharges":monthly,
        "TotalCharges":total
    }

    input_df = pd.DataFrame([row])

    for col, encoder in encoders.items():

        if col == "Churn":
            continue

        if col in input_df.columns:

            input_df[col] = encoder.transform(
                input_df[col]
            )

    prediction = model.predict(
        input_df
    )[0]

    probability = model.predict_proba(
        input_df
    )[0][1]

    st.subheader(
        "Prediction Result"
    )

    st.progress(
        float(probability)
    )

    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            "Churn Probability",
            f"{probability*100:.2f}%"
        )

    with col2:
        if prediction == 1:
            st.error(
                "Customer likely to churn"
            )
        else:
            st.success(
                "Customer likely to stay"
            )