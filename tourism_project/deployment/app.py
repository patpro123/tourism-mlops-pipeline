"""Streamlit app: predict whether a customer will buy the Wellness Tourism Package."""
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

MODEL_PATH = Path(__file__).parent / "best_model.joblib"


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


st.set_page_config(page_title="Wellness Tourism Package Predictor", page_icon="🧳")
st.title("🧳 Wellness Tourism Package - Purchase Predictor")
st.write("Enter the customer and pitch details to estimate the likelihood that the customer will buy the package.")

col1, col2 = st.columns(2)
with col1:
    st.subheader("Customer")
    age = st.number_input("Age", 18, 100, 35)
    gender = st.selectbox("Gender", ["Male", "Female"])
    marital = st.selectbox("Marital status", ["Single", "Married", "Divorced"])
    occupation = st.selectbox("Occupation", ["Salaried", "Small Business", "Large Business", "Free Lancer"])
    designation = st.selectbox("Designation", ["Executive", "Manager", "Senior Manager", "AVP", "VP"])
    income = st.number_input("Monthly income", 1000, 200000, 22000, step=500)
    city_tier = st.selectbox("City tier", [1, 2, 3])
    passport = st.selectbox("Holds a valid passport?", ["Yes", "No"])
    own_car = st.selectbox("Owns a car?", ["Yes", "No"])
with col2:
    st.subheader("Trip & pitch")
    persons = st.number_input("Number of persons visiting", 1, 10, 3)
    children = st.number_input("Children (under 5) visiting", 0, 5, 1)
    trips = st.number_input("Average trips per year", 0, 25, 3)
    star = st.selectbox("Preferred property star", [3, 4, 5])
    contact = st.selectbox("Type of contact", ["Self Enquiry", "Company Invited"])
    product = st.selectbox("Product pitched", ["Basic", "Standard", "Deluxe", "Super Deluxe", "King"])
    duration = st.number_input("Duration of pitch (minutes)", 1, 130, 15)
    followups = st.number_input("Number of follow-ups", 0, 10, 4)
    satisfaction = st.slider("Pitch satisfaction score", 1, 5, 3)

# inputs -> dataframe (same columns as the training data, in the same order)
input_df = pd.DataFrame([{
    "Age": age, "TypeofContact": contact, "CityTier": city_tier, "DurationOfPitch": duration,
    "Occupation": occupation, "Gender": gender, "NumberOfPersonVisiting": persons, "NumberOfFollowups": followups,
    "ProductPitched": product, "PreferredPropertyStar": star, "MaritalStatus": marital, "NumberOfTrips": trips,
    "Passport": int(passport == "Yes"), "PitchSatisfactionScore": satisfaction, "OwnCar": int(own_car == "Yes"),
    "NumberOfChildrenVisiting": children, "Designation": designation, "MonthlyIncome": income,
}])

st.subheader("Input summary")
st.dataframe(input_df, width="stretch")

if st.button("Predict", type="primary"):
    if not MODEL_PATH.exists():
        st.error("Model file not found. Run the GitHub Actions pipeline so it commits best_model.joblib.")
    else:
        proba = float(load_model().predict_proba(input_df)[0, 1])
        if proba >= 0.5:
            st.success(f"Likely to purchase - probability {proba:.1%}")
        else:
            st.warning(f"Unlikely to purchase - probability {proba:.1%}")
        st.progress(proba)
