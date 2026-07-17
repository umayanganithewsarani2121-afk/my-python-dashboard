import streamlit as st
import pandas as pd
import joblib
import plotly.express as px
from datetime import datetime

st.set_page_config(page_title="PhytoIntel AI", layout="wide")
st.title("🌿 PhytoIntel AI - Plant Extinction Risk Predictor")
st.markdown("**According to your KDU Research Paper**")

# Load model
model = joblib.load('phytointel_model.pkl')

st.sidebar.header("🌍 Enter Your Area's Environmental Data")

Tmax = st.sidebar.slider("Max Temperature (Tmax) °C", 15.0, 45.0, 32.0)
Tmin = st.sidebar.slider("Min Temperature (Tmin) °C", 10.0, 30.0, 24.0)
Psum = st.sidebar.slider("Daily Precipitation (Psum) mm", 0.0, 150.0, 5.0)
latitude = st.sidebar.number_input("Latitude", 5.9, 9.8, 6.8)
longitude = st.sidebar.number_input("Longitude", 79.0, 82.0, 80.5)

# Extra user-friendly inputs
date_input = st.sidebar.date_input("Select Date", datetime.now())
day_of_year = date_input.timetuple().tm_yday

st.sidebar.markdown("---")
st.sidebar.info("Adjust values according to your local area conditions")

# Create input data
input_data = pd.DataFrame({
    'Tmax': [Tmax],
    'Tmin': [Tmin],
    'Psum': [Psum],
    'latitude': [latitude],
    'longitude': [longitude],
    'day_of_year': [day_of_year],
    'month': [date_input.month],
    'Thermal_Stress': [Tmax - Tmin],
    'High_Temp_Low_Rain': [Tmax * (1 - Psum)],
    'Tmax_lag1': [Tmax],
    'Tmax_rolling_mean_7': [Tmax],
    'Psum_rolling_mean_7': [Psum],
    'Tmax_rolling_mean_30': [Tmax],
    'Psum_rolling_mean_30': [Psum],
    'Drought_Days': [15]
})

# Ensure correct column order
if hasattr(model, 'feature_names_in_'):
    input_data = input_data[model.feature_names_in_]

# Prediction
risk_score = model.predict(input_data)[0]

# Results
col1, col2 = st.columns([3, 2])
with col1:
    st.metric("**Extinction Risk Score (0-1)**", f"{risk_score:.4f}", 
              delta="High Risk" if risk_score > 0.6 else "Medium" if risk_score > 0.3 else "Low Risk")

with col2:
    if risk_score > 0.6:
        st.error("🔴 HIGH RISK - Immediate Action Needed")
    elif risk_score > 0.3:
        st.warning("🟠 MEDIUM RISK - Monitor Closely")
    else:
        st.success("🟢 LOW RISK")

st.subheader("📍 Current Conditions Analysis")
fig = px.scatter(x=[Tmax], y=[Psum], 
                 labels={'x': 'Max Temperature (°C)', 'y': 'Precipitation (mm)'},
                 title="Risk Assessment: Temperature vs Precipitation")
st.plotly_chart(fig)

if st.button("💡 Show Conservation Recommendations"):
    st.success("""
    **Recommended Actions:**
    - Establish Thermal Refugia in high-risk areas
    - Monitor closely during January - March period
    - Consider moisture conservation techniques
    - Integrate with satellite data for better accuracy (Version 2.0)
    """)

st.caption("PhytoIntel AI - Built for KDU IRC'26 Research Paper (© U.T's)")