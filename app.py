import streamlit as st
import pandas as pd
import numpy as np
import pickle
import time

# --- Page Configuration ---
st.set_page_config(page_title="Student Success Predictor", page_icon="🎓", layout="centered")

# --- Custom CSS for Styling & Animation ---
st.markdown("""
    <style>
    .main {
        background-color: #f0f2f6;
    }
    .stButton>button {
        width: 100%;
        border-radius: 20px;
        height: 3em;
        background-color: #4CAF50;
        color: white;
        transition: 0.3s;
    }
    .stButton>button:hover {
        background-color: #45a049;
        transform: scale(1.02);
    }
    [data-testid="stMetricValue"] {
        font-size: 40px;
        color: #1f77b4;
    }
    </style>
    """, unsafe_allow_html=True)

# --- Load Model ---
@st.cache_resource
def load_model():
    with open('model (8).pkl', 'rb') as file:
        return pickle.load(file)

model = load_model()

# --- App Header ---
st.title("🎓 Student Performance Predictor")
st.markdown("Enter the student's details below to predict their success probability.")

# --- Input Form ---
with st.container():
    st.subheader("📊 Student Metrics")
    col1, col2 = st.columns(2)

    with col1:
        gender = st.selectbox("Gender", options=[0, 1], format_func=lambda x: "Male" if x == 1 else "Female")
        age = st.number_input("Age", min_value=10, max_value=25, value=18)
        study_hours = st.slider("Study Hours/Week", 0, 50, 20)
        attendance = st.slider("Attendance Rate (%)", 0.0, 100.0, 85.0) / 100.0
        parent_edu = st.selectbox("Parent Education Level", options=[0, 1, 2, 3], 
                                 help="0: None, 1: Primary, 2: Secondary, 3: Higher")

    with col2:
        internet = st.radio("Internet Access", options=[0, 1], format_func=lambda x: "Yes" if x == 1 else "No")
        extra = st.radio("Extracurricular Activities", options=[0, 1], format_func=lambda x: "Yes" if x == 1 else "No")
        prev_score = st.number_input("Previous Score", 0, 100, 75)
        final_score_feat = st.number_input("Current Final Score Trend", 0, 100, 80)

# --- Prediction Logic ---
if st.button("🚀 Predict Result"):
    # Prepare data for model
    # Note: Model features: gender, age, study_hours_per_week, attendance_rate, parent_education, internet_access, extracurricular, previous_score, final_score
    input_data = np.array([[gender, age, study_hours, attendance, parent_edu, internet, extra, prev_score, final_score_feat]])
    
    with st.spinner('Analyzing student performance...'):
        time.sleep(1.5)  # Artificial delay for effect
        prediction = model.predict(input_data)
        probability = model.predict_proba(input_data)[0][1]

    # --- Animated Results Display ---
    st.divider()
    if prediction[0] == 1:
        st.balloons()
        st.success("### Prediction: High Performance Likely! ✅")
    else:
        st.warning("### Prediction: Improvement Needed ⚠️")
    
    st.metric(label="Success Probability", value=f"{probability*100:.2f}%")
    
    # Progress bar for visual representation
    st.progress(probability)
