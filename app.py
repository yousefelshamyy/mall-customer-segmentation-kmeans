import streamlit as st
import pandas as pd
import pickle

# -------------------- Load Model --------------------
with open("customer_segmentation_model.pkl", "rb") as file:
    model = pickle.load(file)

with open("scaler.pkl", "rb") as file:
    scaler = pickle.load(file)

# -------------------- Page --------------------
st.set_page_config(page_title="Customer Segmentation", page_icon="🛍️")

st.title("🛍️ Customer Segmentation")
st.write("Enter customer information to predict the spending segment.")

# -------------------- Inputs --------------------
gender = st.selectbox("Gender", ["Female", "Male"])
age = st.number_input("Age", min_value=18, max_value=100, value=25)
income = st.number_input("Annual Income (k$)", min_value=0, value=50)
score = st.number_input("Spending Score (1-100)", min_value=1, max_value=100, value=50)

# -------------------- Prediction --------------------
if st.button("Predict Segment"):

    gender = 1 if gender == "Male" else 0

    input_data = pd.DataFrame({
        "Gender": [gender],
        "Age": [age],
        "Annual Income (k$)": [income],
        "Spending Score (1-100)": [score]
    })

    input_scaled = scaler.transform(input_data)

    prediction = model.predict(input_scaled)[0]

    segments = {
        0: "🟡 Mid-High Spending",
        1: "🔴 Lowest Spending",
        2: "🟢 High Spending",
        3: "🟠 Mid-Low Spending"
    }

    st.success(f"Predicted Segment: {segments[prediction]}")