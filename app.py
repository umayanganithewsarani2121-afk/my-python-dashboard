import streamlit as st
import pandas as pd
import joblib
import plotly.express as px
from datetime import datetime

st.set_page_config(page_title="PhytoIntel AI", layout="wide")

st.title("🌿 PhytoIntel AI - Plant Extinction Risk Predictor")
st.markdown("**International Research Conference'26**")

# Load model
model = joblib.load('phytointel_model.pkl')

st.sidebar.header("Enter Your Area's Environmental Data")

Tmax = st.sidebar.slider("Max Temperature (Tmax) °C", 15.0, 45.0, 26.0, key="tmax")
Tmin = st.sidebar.slider("Min Temperature (Tmin) °C", 10.0, 30.0, 22.0, key="tmin")
Psum = st.sidebar.slider("Daily Precipitation (Psum) mm", 0.0, 150.0, 12.0, key="psum")

latitude = st.sidebar.number_input("Latitude", 5.9, 9.8, 6.4167, key="lat")
longitude = st.sidebar.number_input("Longitude", 79.0, 82.0, 80.4167, key="lon")

date_input = st.sidebar.date_input("Select Date", datetime.now(), key="date")
day_of_year = date_input.timetuple().tm_yday
month = date_input.month

# ==================== IMPROVED FEATURE ENGINEERING ====================
input_dict = {
    'latitude': latitude,
    'longitude': longitude,
    'Tmax': Tmax,
    'Tmin': Tmin,
    'Psum': Psum,
    'day_of_year': day_of_year,
    'month': month,
    
    # Critical engineered features
    'Thermal_Stress': Tmax - Tmin,
    'High_Temp_Low_Rain': Tmax * (1 - min(Psum / 50, 1)),           # Strong dry penalty
    'Tmax_lag1': Tmax,
    'Tmax_rolling_mean_7': round(Tmax * 0.97 + 0.8, 2),            # Slight variation
    'Psum_rolling_mean_7': round(Psum * 1.15, 2),
    'Tmax_rolling_mean_30': round(Tmax * 1.03, 2),
    'Psum_rolling_mean_30': round(Psum * 0.85, 2),
    'Drought_Days': 1 if Psum < 5 else 0
}

input_data = pd.DataFrame([input_dict])

# Align columns with model's expected features
if hasattr(model, 'feature_names_in_'):
    input_data = input_data.reindex(columns=model.feature_names_in_, fill_value=0)

# ==================== PREDICTION ====================
risk_score = model.predict(input_data)[0]

# ==================== DEBUG ====================
st.write("### Debug Information")
st.dataframe(input_data.round(4), use_container_width=True)

# ==================== RESULTS ====================
col1, col2 = st.columns([3, 2])
with col1:
    st.metric("**Extinction Risk Score (0-1)**", f"{risk_score:.4f}")

with col2:
    if risk_score > 0.65:
        st.error("🔴 HIGH RISK - Immediate Action Needed")
    elif risk_score > 0.40:
        st.warning("🟠 MEDIUM RISK - Monitor Closely")
    else:
        st.success("🟢 LOW RISK")

st.subheader("Current Conditions Analysis")
fig = px.scatter(x=[Tmax], y=[Psum], 
                 labels={'x': 'Max Temperature (°C)', 'y': 'Precipitation (mm)'},
                 title="Risk Assessment: Temperature vs Precipitation")
st.plotly_chart(fig, use_container_width=True)