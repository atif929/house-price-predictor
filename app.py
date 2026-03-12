import streamlit as st
import pandas as pd
import numpy as np
import joblib

# --- PAGE CONFIG ---
st.set_page_config(page_title="RealEstate AI", page_icon="🏠", layout="centered")

# --- CUSTOM CSS FOR BEAUTIFUL UI ---
st.markdown("""
    <style>
    .main {
        background-color: #0e1117;
    }
    .stButton>button {
        width: 100%;
        border-radius: 5px;
        height: 3em;
        background-color: #ff4b4b;
        color: white;
        font-weight: bold;
    }
    .result-box {
        padding: 20px;
        border-radius: 10px;
        background-color: #1e2130;
        text-align: center;
        border: 1px solid #ff4b4b;
    }
    </style>
    """, unsafe_allow_html=True)

# --- LOAD MODEL ---
@st.cache_resource
def load_model():
    model = joblib.load('house_model.pkl')
    features = joblib.load('features.pkl')
    return model, features

try:
    model, feature_names = load_model()
except:
    st.error("⚠️ 'house_model.pkl' not found. Please save your model from the notebook first!")
    st.stop()

# --- HEADER ---
st.title("🏠 RealEstate Price AI")
st.write("Predict the market value of a house in King County using Machine Learning.")
st.divider()

# --- INPUT SECTION ---
st.sidebar.header("🔧 House Specifications")

# We use the key features that impacted your 0.85 score
living_area = st.sidebar.slider("Living Area (sqft)", 300, 10000, 2000)
grade = st.sidebar.select_slider("Construction Grade", options=list(range(1, 14)), value=7)
view = st.sidebar.slider("View Quality (0-4)", 0, 4, 0)
condition = st.sidebar.slider("House Condition (1-5)", 1, 5, 3)
waterfront = st.sidebar.selectbox("Waterfront Property?", ["No", "Yes"])
waterfront_val = 1 if waterfront == "Yes" else 0

col1, col2 = st.columns(2)
with col1:
    bedrooms = st.number_input("Bedrooms", 1, 10, 3)
    floors = st.number_input("Floors", 1.0, 3.5, 1.0, step=0.5)
    zipcode = st.number_input("Zipcode", value=98103)

with col2:
    bathrooms = st.number_input("Bathrooms", 0.5, 8.0, 2.0, step=0.25)
    year_built = st.number_input("Year Built", 1900, 2026, 1990)
    sqft_above = st.number_input("Sqft Above Ground", 300, 10000, 1800)

# Location is critical for your 0.85 score!
st.subheader("📍 Precise Location")
lat = st.number_input("Latitude", value=47.6, format="%.4f")
long = st.number_input("Longitude", value=-122.3, format="%.4f")

# --- PREDICTION LOGIC ---
if st.button("Calculate Estimated Value"):
    # Create input dataframe in the EXACT order the model expects
    input_data = pd.DataFrame([[
        living_area, grade, view, bedrooms, bathrooms, waterfront_val, 
        sqft_above, floors, condition, year_built, zipcode, lat, long
    ]], columns=feature_names)
    
    prediction = model.predict(input_data)[0]
    
    # --- DISPLAY RESULT ---
    st.markdown(f"""
        <div class="result-box">
            <h3 style='color: white;'>Estimated Market Price</h3>
            <h1 style='color: #ff4b4b;'>${prediction:,.2f}</h1>
            <p style='color: #888;'>Model Accuracy (R²): 85.3%</p>
        </div>
    """, unsafe_allow_html=True)

    # Contextual Advice
    if prediction > 1000000:
        st.success("💎 This is a Luxury Tier property.")
    elif prediction < 300000:
        st.info("🏡 This is considered an Affordable Entry property for this area.")