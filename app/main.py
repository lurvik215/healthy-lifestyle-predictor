import streamlit as st
import pandas as pd
import joblib
import os

# --- 1. Setup and Load Artifacts ---
st.set_page_config(page_title="Healthy Lifestyle Predictor", layout="centered")

# Define paths to your saved models
MODEL_DIR = os.path.join(os.path.dirname(__file__), '/home/lurvik/healthy-lifestyle-predictor/models')
try:
    model = joblib.load(os.path.join(MODEL_DIR, 'best_model.pkl'))
    scaler = joblib.load(os.path.join(MODEL_DIR, 'scaler.pkl'))
    encoder = joblib.load(os.path.join(MODEL_DIR, 'ohe_encoder.pkl'))
except FileNotFoundError:
    st.error("Model artifacts not found. Please ensure you have run the training scripts.")
    st.stop()

# Define feature categories based on your training data
categorical_cols = ['Smoker?', 'Living in?', 'Food preference']
numerical_cols = ['Age', 'BMI', 'Illness count last year', 'Specific ailments']
lifestyle_cols = [
    'Follow Diet', 'Physical activity', 'Regular sleeping hours', 
    'Alcohol consumption', 'Social interaction', 'Taking supplements', 
    'Mental health management'
]

# --- 2. Build the User Interface ---
st.title("🌿 Healthy Lifestyle Predictor")
st.write("Enter your lifestyle details below to predict your overall health status.")

# Create two columns for better layout
col1, col2 = st.columns(2)

with col1:
    st.subheader("Personal Details")
    age = st.number_input("Age", min_value=0, max_value=100, value=30)
    bmi = st.number_input("BMI", min_value=10.0, max_value=50.0, value=22.5, format="%.1f")
    living_in = st.selectbox("Living in?", ["URBAN", "RURAL"])
    smoker = st.selectbox("Smoker?", ["NO", "YES", "Cannot say"])
    food_pref = st.selectbox("Food preference", ["DX1", "DX2", "DX3", "DX4", "DX5", "DX6", "Unknown"])
    
    st.subheader("Medical History")
    illness_count = st.number_input("Illness count last year", min_value=0, max_value=10, value=1)
    specific_ailments = st.number_input("Specific ailments (Count)", min_value=0, max_value=50, value=0)

with col2:
    st.subheader("Lifestyle Factors (0 = No, 1 = Yes)")
    follow_diet = st.selectbox("Follow Diet", [0.0, 1.0])
    physical_activity = st.selectbox("Physical Activity", [0.0, 1.0])
    sleeping_hours = st.selectbox("Regular Sleeping Hours", [0.0, 1.0])
    alcohol = st.selectbox("Alcohol Consumption", [0.0, 1.0])
    social = st.selectbox("Social Interaction", [0.0, 1.0])
    supplements = st.selectbox("Taking Supplements", [0.0, 1.0])
    mental_health = st.selectbox("Mental Health Management", [0.0, 1.0])

# --- 3. Process Input and Predict ---
if st.button("Predict Health Status", type="primary"):
    
    # 1. Gather all inputs into a single-row DataFrame
    input_data = {
        'Age': [age], 'BMI': [bmi], 'Living in?': [living_in], 
        'Smoker?': [smoker], 'Food preference': [food_pref],
        'Illness count last year': [illness_count], 'Specific ailments': [specific_ailments],
        'Follow Diet': [follow_diet], 'Physical activity': [physical_activity],
        'Regular sleeping hours': [sleeping_hours], 'Alcohol consumption': [alcohol],
        'Social interaction': [social], 'Taking supplements': [supplements],
        'Mental health management': [mental_health]
    }
    input_df = pd.DataFrame(input_data)
    
    # 2. Encode Categoricals
    encoded_arrays = encoder.transform(input_df[categorical_cols])
    encoded_df = pd.DataFrame(encoded_arrays, columns=encoder.get_feature_names_out(categorical_cols))
    
    # 3. Scale Numericals
    input_df[numerical_cols] = scaler.transform(input_df[numerical_cols])
    
    # 4. Merge Data (Drop original categoricals, add encoded ones)
    final_features = pd.concat([input_df.drop(columns=categorical_cols), encoded_df], axis=1)
    
    # Ensure column order matches exactly what the model expects
    expected_cols = model.feature_names_in_
    final_features = final_features[expected_cols]
    
    # 5. Make Prediction
    prediction = model.predict(final_features)[0]
    probability = model.predict_proba(final_features)[0][1]
    
    # 6. Display Result
    st.divider()
    if prediction == 1:
        st.success(f"🎉 **Prediction: Healthy!** (Confidence: {probability:.2%})")
        st.balloons()
    else:
        st.error(f"⚠️ **Prediction: Unhealthy.** (Confidence: {1 - probability:.2%})")
        st.write("Consider adjusting your lifestyle factors like diet, sleep, or physical activity.")