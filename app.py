import streamlit as st
import plotly.express as px
from plotly.subplots import make_subplots
import plotly.graph_objects as go
import matplotlib.pyplot as plt
import pandas as pd
from streamlit_option_menu import option_menu
import pickle
from PIL import Image
import numpy as np
import plotly.figure_factory as ff
from code.DiseaseModel import DiseaseModel
from code.helper import prepare_symptoms_array
import seaborn as sns
import joblib

# ============================================================================
# CUSTOM STYLING AND THEME CONFIGURATION
# ============================================================================

# Set page configuration
st.set_page_config(
    page_title="🏥 Disease Prediction System",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS for attractive theme
st.markdown("""
<style>
    /* Main background and fonts */
    body {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
        color: #000000;
    }
    
    .main {
        background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
        border-radius: 10px;
        color: #000000;
    }
    
    /* Streamlit container styling */
    .stApp {
        background: #f8f9fa;
        color: #000000;
    }
    
    /* All text elements - BLACK */
    * {
        color: #000000 !important;
    }
    
    p, span, div, label {
        color: #000000 !important;
    }
    
    /* Title styling */
    h1, h2, h3, h4, h5, h6 {
        color: #000000 !important;
        font-weight: 700;
        margin-bottom: 20px;
    }
    
    h1 {
        color: #000000 !important;
        font-size: 2.5em;
        text-shadow: 2px 2px 4px rgba(0,0,0,0.1);
    }
    
    h3 {
        color: #000000 !important;
    }
    
    h4 {
        color: #000000 !important;
    }
    
    /* Button styling */
    .stButton > button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        border-radius: 25px;
        padding: 12px 30px;
        font-size: 16px;
        font-weight: 600;
        cursor: pointer;
        box-shadow: 0 4px 15px rgba(102, 126, 234, 0.4);
        transition: transform 0.2s, box-shadow 0.2s;
    }
    
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 20px rgba(102, 126, 234, 0.6);
    }
    
    /* Input field styling */
    .stNumberInput > div > div > input,
    .stTextInput > div > div > input,
    .stSelectbox > div > div > select,
    textarea,
    input[type="text"],
    input[type="number"],
    [data-baseweb="input"] input,
    [data-baseweb="select"] input {
        background-color: #f7fbff !important;
        border: 2px solid #e0e6ed;
        border-radius: 10px;
        padding: 10px;
        font-size: 14px;
        color: #000000 !important;
        -webkit-text-fill-color: #000000 !important;
    }
    
    .stNumberInput > div > div > input:focus,
    .stTextInput > div > div > input:focus,
    .stSelectbox > div > div > select:focus {
        border-color: #667eea;
        box-shadow: 0 0 0 3px rgba(102, 126, 234, 0.1);
    }
    
    /* Success and error messages */
    .stSuccess {
        background: linear-gradient(135deg, #11998e 0%, #38ef7d 100%);
        color: white;
        border-radius: 10px;
        padding: 20px;
        font-size: 16px;
        font-weight: 600;
        box-shadow: 0 4px 15px rgba(17, 153, 142, 0.3);
    }
    
    .stSuccess p {
        color: white !important;
    }
    
    .stError {
        background: linear-gradient(135deg, #eb3349 0%, #f45c43 100%);
        color: white;
        border-radius: 10px;
        padding: 20px;
    }
    
    .stError p {
        color: white !important;
    }
    
    .stWarning {
        background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
        color: white;
        border-radius: 10px;
        padding: 20px;
    }
    
    .stWarning p {
        color: white !important;
    }
    
    /* Sidebar styling */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #667eea 0%, #764ba2 100%);
        color: #000000;
    }
    
    [data-testid="stSidebar"] * {
        color: #000000 !important;
    }
    
    [data-testid="stSidebar"] label {
        color: #000000 !important;
        font-weight: 600;
    }
    
    [data-testid="stSidebar"] p {
        color: #000000 !important;
    }
    
    [data-testid="stSidebar"] span {
        color: #000000 !important;
    }
    
    /* Tabs styling */
    .stTabs [data-baseweb="tab-list"] button {
        color: #000000 !important;
        font-weight: 600;
        border-radius: 10px;
    }
    
    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: #000000 !important;
    }
    
    .stTabs [aria-selected="true"] * {
        color: #000000 !important;
    }
    
    /* Metric and info boxes */
    .metric-box {
        background: white;
        border-radius: 15px;
        padding: 20px;
        box-shadow: 0 4px 15px rgba(0, 0, 0, 0.1);
        border-left: 5px solid #667eea;
        color: #000000;
    }
    
    .metric-box * {
        color: #000000 !important;
    }
    
    /* Risk level styling */
    .risk-high {
        background: linear-gradient(135deg, #ff6b6b 0%, #ee5a6f 100%);
        color: white;
        padding: 20px;
        border-radius: 10px;
        text-align: center;
        font-size: 20px;
        font-weight: 700;
    }
    
    .risk-high * {
        color: white !important;
    }
    
    .risk-medium {
        background: linear-gradient(135deg, #ffa502 0%, #ffb703 100%);
        color: white;
        padding: 20px;
        border-radius: 10px;
        text-align: center;
        font-size: 20px;
        font-weight: 700;
    }
    
    .risk-medium * {
        color: white !important;
    }
    
    .risk-low {
        background: linear-gradient(135deg, #38ef7d 0%, #11998e 100%);
        color: white;
        padding: 20px;
        border-radius: 10px;
        text-align: center;
        font-size: 20px;
        font-weight: 700;
    }
    
    .risk-low * {
        color: white !important;
    }
    
    /* Card styling for sections */
    .info-card {
        background: white;
        border-radius: 15px;
        padding: 25px;
        margin: 15px 0;
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.08);
        border-top: 4px solid #667eea;
        color: #000000;
    }
    
    .info-card * {
        color: #000000 !important;
    }
    
    .info-card p {
        color: #000000 !important;
    }
    
    .info-card h3 {
        color: #000000 !important;
    }
    
    .info-card h4 {
        color: #000000 !important;
    }
    
    .info-card ul {
        color: #000000 !important;
    }
    
    .info-card li {
        color: #000000 !important;
    }
    
    /* Checkbox styling */
    .stCheckbox > label {
        font-weight: 600;
        color: #000000 !important;
    }
    
    .stCheckbox * {
        color: #000000 !important;
    }
    
    /* Selectbox and others */
    .stSelectbox > label {
        color: #000000 !important;
    }
    
    .stNumberInput > label {
        color: #000000 !important;
    }
    
    .stTextInput > label {
        color: #000000 !important;
    }
    
    /* Multiselect */
    .stMultiSelect > label {
        color: #000000 !important;
    }
    
    /* Multiselect box styling */
    [data-baseweb="tag"] {
        background-color: white !important;
        border: 2px solid #667eea !important;
        color: #000000 !important;
    }
    
    .stMultiSelect {
        background-color: white !important;
    }
    
    .stMultiSelect > div {
        background-color: white !important;
    }
    
    .stMultiSelect input {
        background-color: white !important;
        color: #000000 !important;
    }
    
    /* Multiselect options container */
    [data-baseweb="select"] {
        background-color: white !important;
    }
    
    [data-baseweb="select"] > div {
        background-color: white !important;
    }
    
    [data-baseweb="select"] input {
        background-color: white !important;
        color: #000000 !important;
    }
    
    [data-baseweb="listbox"] {
        background-color: white !important;
    }
    
    [data-baseweb="listbox"] > div {
        background-color: white !important;
        color: #000000 !important;
    }
    
    [data-baseweb="option"] {
        background-color: white !important;
        color: #000000 !important;
    }
</style>
""", unsafe_allow_html=True)

# ============================================================================
# LOAD MODELS
# ============================================================================

diabetes_model = joblib.load("models/diabetes_model.sav")
heart_model = joblib.load("models/heart_disease_model.sav")
parkinson_model = joblib.load("models/parkinsons_model.sav")
lung_cancer_model = joblib.load('models/lung_cancer_model.sav')
breast_cancer_model = joblib.load('models/breast_cancer.sav')
chronic_disease_model = joblib.load('models/chronic_model.sav')
hepatitis_model = joblib.load('models/hepititisc_model.sav')
liver_model = joblib.load('models/liver_model.sav')


# ============================================================================
# SIDEBAR NAVIGATION
# ============================================================================

with st.sidebar:
    st.markdown("### 🏥 Disease Prediction")
    st.markdown("---")
    selected = option_menu(
        menu_title=None,
        options=['Disease Prediction', 'Diabetes Prediction', 'Heart Disease Prediction' 
            ],
        icons=['🔍', '🩺', '❤️', '🧠', '💨', '👙'],
        default_index=0,
        styles={
            "container": {"padding": "5px", "background-color": "#f0f2f6"},
            "icon": {"color": "#667eea", "font-size": "20px"},
            "nav-link": {
                "font-size": "15px",
                "text-align": "left",
                "margin": "5px",
                "color": "#2c3e50",
                "--hover-color": "#667eea",
            },
            "nav-link-selected": {
                "background-color": "#667eea",
                "color": "white",
                "border-radius": "10px",
            },
        }
    )
    
    st.markdown("---")
    st.markdown("""
    <div class='info-card' style='background: white; border-left: 4px solid #667eea;'>
        <p><strong>📋 Disclaimer:</strong> This system is for educational and awareness purposes only. 
        It is NOT a substitute for professional medical diagnosis. Please consult a qualified healthcare provider 
        for any health concerns.</p>
    </div>
    """, unsafe_allow_html=True)




# ============================================================================
# HOME / DISEASE PREDICTION BY SYMPTOMS PAGE
# ============================================================================

if selected == 'Disease Prediction':
    # Page header
    st.markdown("""
        <div style='text-align: center; margin-bottom: 30px;'>
            <h1>🔍 Disease Prediction by Symptoms</h1>
            <p style='font-size: 16px; color: #555;'>Identify potential diseases based on your symptoms</p>
        </div>
    """, unsafe_allow_html=True)
    
    # Create disease class and load ML model
    disease_model = DiseaseModel()
    disease_model.load_xgboost('model/xgboost_model.json')
    
    st.markdown("""
        <div class='info-card'>
            <p><strong>ℹ️ How it works:</strong> Select your symptoms from the list below, and our machine learning model 
            will analyze them to predict potential diseases. This is for informational purposes and should not replace professional medical advice.</p>
        </div>
    """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    st.markdown("<div class='info-card'><h3>🩺 Select Your Symptoms</h3></div>", unsafe_allow_html=True)
    
    symptoms = st.multiselect(
        '📋 Choose any symptoms you are experiencing:',
        options=disease_model.all_symptoms,
        help="Select one or more symptoms from the available options"
    )
    
    X = prepare_symptoms_array(symptoms)
    
    st.markdown("---")
    
    # Prediction button
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        predict_button = st.button('🔬 Analyze Symptoms', use_container_width=True)
    
    # Trigger XGBoost model
    if predict_button:
        if len(symptoms) == 0:
            st.warning("⚠️ Please select at least one symptom for analysis")
        else:
            prediction, prob = disease_model.predict(X)
            
            st.markdown("---")
            st.markdown("<div style='text-align: center; margin-top: 30px;'></div>", unsafe_allow_html=True)
            
            # Display prediction result
            if prob > 0.7:
                st.markdown(f"<div class='risk-high'>⚠️ PREDICTED DISEASE: {prediction}</div>", unsafe_allow_html=True)
                st.markdown(f"<p style='text-align: center; font-size: 18px; color: #ff6b6b;'><strong>Confidence: {prob*100:.2f}%</strong></p>", unsafe_allow_html=True)
            elif prob > 0.4:
                st.markdown(f"<div class='risk-medium'>⚠️ POSSIBLE DISEASE: {prediction}</div>", unsafe_allow_html=True)
                st.markdown(f"<p style='text-align: center; font-size: 18px; color: #ffa502;'><strong>Confidence: {prob*100:.2f}%</strong></p>", unsafe_allow_html=True)
            else:
                st.markdown(f"<div class='risk-low'>✅ LOW RISK: {prediction}</div>", unsafe_allow_html=True)
                st.markdown(f"<p style='text-align: center; font-size: 18px; color: #38ef7d;'><strong>Confidence: {prob*100:.2f}%</strong></p>", unsafe_allow_html=True)
            
            st.markdown("---")
            
            # Display detailed information in tabs
            tab1, tab2 = st.tabs(["📖 Description", "⚕️ Precautions"])
            
            with tab1:
                st.markdown("<div class='info-card'>", unsafe_allow_html=True)
                st.markdown(disease_model.describe_predicted_disease())
                st.markdown("</div>", unsafe_allow_html=True)
            
            with tab2:
                st.markdown("<div class='info-card'><h4>Recommended Precautions:</h4>", unsafe_allow_html=True)
                precautions = disease_model.predicted_disease_precautions()
                for i in range(min(4, len(precautions))):
                    st.markdown(f"**{i+1}. {precautions[i]}**")
                st.markdown("</div>", unsafe_allow_html=True)
            
            st.markdown("""
                <div class='info-card' style='background: #fff3cd; border-left: 4px solid #ffc107;'>
                    <p><strong>⚕️ Important:</strong> This prediction is based on symptoms only and is for educational purposes. 
                    Please consult with a qualified healthcare provider for proper diagnosis and treatment.</p>
                </div>
            """, unsafe_allow_html=True)




# ============================================================================
# DIABETES PREDICTION PAGE
# ============================================================================

if selected == 'Diabetes Prediction':
    # Page header
    st.markdown("""
        <div style='text-align: center; margin-bottom: 30px;'>
            <h1>🩺 Diabetes Prediction</h1>
            <p style='font-size: 16px; color: #555;'>Predict your diabetes risk using machine learning</p>
        </div>
    """, unsafe_allow_html=True)
    
    # Try to display image if available
    try:
        image = Image.open('d3.jpg')
        col1, col2, col3 = st.columns([1, 2, 1])
        with col2:
            st.image(image, use_column_width=True)
    except:
        st.info("📷 Diabetes image not available")
    
    st.markdown("---")
    
    # User information section
    st.markdown("<div class='info-card'><h3>👤 Personal Information</h3></div>", unsafe_allow_html=True)
    name = st.text_input("📝 Enter your name:", placeholder="Your full name")
    
    st.markdown("<div class='info-card'><h3>⚕️ Health Parameters</h3></div>", unsafe_allow_html=True)
    
    # Input fields in organized columns
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("**Pregnancies**")
        Pregnancies = st.number_input("Number of Pregnancies", min_value=0, max_value=17, value=0)
        
    with col2:
        st.markdown("**Glucose Level (mg/dL)**")
        Glucose = st.number_input("Glucose level", min_value=0, max_value=300, value=120)
        
    with col3:
        st.markdown("**Blood Pressure (mmHg)**")
        BloodPressure = st.number_input("Blood pressure value", min_value=0, max_value=200, value=80)
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("**Skin Thickness (mm)**")
        SkinThickness = st.number_input("Skin thickness value", min_value=0, max_value=100, value=30)
    
    with col2:
        st.markdown("**Insulin (mIU/mL)**")
        Insulin = st.number_input("Insulin value", min_value=0, max_value=900, value=80)
        
    with col3:
        st.markdown("**BMI (kg/m²)**")
        BMI = st.number_input("BMI value", min_value=10.0, max_value=70.0, value=25.0)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("**Diabetes Pedigree Function**")
        DiabetesPedigreefunction = st.number_input("Diabetes pedigree function value", min_value=0.0, max_value=2.5, value=0.5)
    
    with col2:
        st.markdown("**Age (years)**")
        Age = st.number_input("Age", min_value=1, max_value=120, value=30)
    
    st.markdown("---")
    
    # Prediction button
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        predict_button = st.button("🔬 Get Diabetes Test Result", use_container_width=True)
    
    # Make prediction
    if predict_button:
        diabetes_prediction = diabetes_model.predict(
            [[Pregnancies, Glucose, BloodPressure, SkinThickness, Insulin, BMI, DiabetesPedigreefunction, Age]])
        
        st.markdown("---")
        st.markdown("<div style='text-align: center; margin-top: 20px;'></div>", unsafe_allow_html=True)
        
        if diabetes_prediction[0] == 1:
            st.markdown("<div class='risk-high'>⚠️ HIGH RISK: Diabetes Detected</div>", unsafe_allow_html=True)
            st.markdown(f"""
                <div class='info-card'>
                    <p><strong>Result for {name}:</strong> We recommend you consult with a healthcare provider 
                    immediately for further testing and medical advice.</p>
                </div>
            """, unsafe_allow_html=True)
            try:
                image = Image.open('positive.jpg')
                st.image(image, caption='Risk Status', use_column_width=True)
            except:
                pass
        else:
            st.markdown("<div class='risk-low'>✅ LOW RISK: No Diabetes Detected</div>", unsafe_allow_html=True)
            st.markdown(f"""
                <div class='info-card'>
                    <p><strong>Congratulations, {name}!</strong> Based on your health parameters, 
                    the prediction indicates low diabetes risk. Continue maintaining a healthy lifestyle!</p>
                </div>
            """, unsafe_allow_html=True)
            try:
                image = Image.open('negative.jpg')
                st.image(image, caption='Risk Status', use_column_width=True)
            except:
                pass
        
        # Health tips
        st.markdown("""
            <div class='info-card'>
                <h4>💡 Health Recommendations:</h4>
                <ul>
                    <li>Maintain a balanced diet low in sugar and refined carbohydrates</li>
                    <li>Exercise regularly (at least 30 minutes per day)</li>
                    <li>Monitor your weight and BMI</li>
                    <li>Get regular health checkups</li>
                    <li>Reduce stress through meditation or yoga</li>
                </ul>
            </div>
        """, unsafe_allow_html=True)
        
        



# ============================================================================
# HEART DISEASE PREDICTION PAGE
# ============================================================================

if selected == 'Heart Disease Prediction':
    # Page header
    st.markdown("""
        <div style='text-align: center; margin-bottom: 30px;'>
            <h1>❤️ Heart Disease Prediction</h1>
            <p style='font-size: 16px; color: #555;'>Assess your cardiovascular health risk</p>
        </div>
    """, unsafe_allow_html=True)
    
    # Try to display image if available
    try:
        image = Image.open('heart2.jpg')
        col1, col2, col3 = st.columns([1, 2, 1])
        with col2:
            st.image(image, use_column_width=True)
    except:
        st.info("📷 Heart disease image not available")
    
    st.markdown("---")
    
    # User information section
    st.markdown("<div class='info-card'><h3>👤 Personal Information</h3></div>", unsafe_allow_html=True)
    name = st.text_input("📝 Enter your name:", placeholder="Your full name", key="heart_name")
    
    st.markdown("<div class='info-card'><h3>⚕️ Cardiovascular Parameters</h3></div>", unsafe_allow_html=True)
    
    # Input fields in organized columns
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("**Age (years)**")
        age = st.number_input("Age", min_value=1, max_value=120, value=50, key="heart_age")
    
    with col2:
        st.markdown("**Gender**")
        display = ("Male", "Female")
        options = list(range(len(display)))
        value = st.selectbox("Gender", options, format_func=lambda x: display[x], key="heart_gender")
        sex = 1 if value == 0 else 0
    
    with col3:
        st.markdown("**Chest Pain Type**")
        display = ("Typical Angina", "Atypical Angina", "Non-Anginal Pain", "Asymptomatic")
        options = list(range(len(display)))
        value = st.selectbox("Chest Pain Type", options, format_func=lambda x: display[x], key="heart_cp")
        cp = value
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("**Resting Blood Pressure (mmHg)**")
        trestbps = st.number_input("Resting Blood Pressure", min_value=0, max_value=300, value=120, key="heart_bp")
    
    with col2:
        st.markdown("**Serum Cholesterol (mg/dL)**")
        chol = st.number_input("Serum Cholesterol", min_value=0, max_value=500, value=200, key="heart_chol")
    
    with col3:
        st.markdown("**Resting ECG**")
        display = ("Normal", "ST-T Wave Abnormality", "Ventricular Hypertrophy")
        options = list(range(len(display)))
        value = st.selectbox("Resting ECG", options, format_func=lambda x: display[x], key="heart_ecg")
        restecg = value
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("**Max Heart Rate Achieved**")
        thalach = st.number_input("Max Heart Rate", min_value=0, max_value=300, value=150, key="heart_hr")
    
    with col2:
        st.markdown("**ST Depression**")
        oldpeak = st.number_input("ST Depression", min_value=0.0, max_value=10.0, value=1.0, key="heart_st")
    
    with col3:
        st.markdown("**Peak Exercise ST Segment**")
        display = ("Upsloping", "Flat", "Downsloping")
        options = list(range(len(display)))
        value = st.selectbox("ST Segment", options, format_func=lambda x: display[x], key="heart_slope")
        slope = value
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("**Major Vessels (0-3)**")
        ca = st.number_input("Number of major vessels", min_value=0, max_value=3, value=0, key="heart_ca")
    
    with col2:
        st.markdown("**Thalassemia**")
        display = ("Normal", "Fixed Defect", "Reversible Defect")
        options = list(range(len(display)))
        value = st.selectbox("Thalassemia", options, format_func=lambda x: display[x], key="heart_thal")
        thal = value
    
    col1, col2 = st.columns(2)
    
    with col1:
        agree = st.checkbox('❤️ Exercise Induced Angina', key="heart_exang")
        exang = 1 if agree else 0
    
    with col2:
        agree1 = st.checkbox('🩸 Fasting Blood Sugar > 120 mg/dL', key="heart_fbs")
        fbs = 1 if agree1 else 0
    
    st.markdown("---")
    
    # Prediction button
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        predict_button = st.button("🔬 Get Heart Disease Test Result", use_container_width=True, key="heart_predict")
    
    # Make prediction
    if predict_button:
        heart_prediction = heart_model.predict([[age, sex, cp, trestbps, chol, fbs, restecg, thalach, exang, oldpeak, slope, ca, thal]])
        
        st.markdown("---")
        st.markdown("<div style='text-align: center; margin-top: 20px;'></div>", unsafe_allow_html=True)
        
        if heart_prediction[0] == 1:
            st.markdown("<div class='risk-high'>⚠️ HIGH RISK: Heart Disease Detected</div>", unsafe_allow_html=True)
            st.markdown(f"""
                <div class='info-card'>
                    <p><strong>Result for {name}:</strong> The prediction indicates a higher risk of heart disease. 
                    Please consult with a cardiologist or medical professional for comprehensive evaluation and treatment.</p>
                </div>
            """, unsafe_allow_html=True)
            try:
                image = Image.open('positive.jpg')
                st.image(image, caption='Risk Status', use_column_width=True)
            except:
                pass
        else:
            st.markdown("<div class='risk-low'>✅ LOW RISK: No Heart Disease Detected</div>", unsafe_allow_html=True)
            st.markdown(f"""
                <div class='info-card'>
                    <p><strong>Congratulations, {name}!</strong> Based on your cardiovascular parameters, 
                    the prediction indicates low heart disease risk. Keep maintaining your heart health!</p>
                </div>
            """, unsafe_allow_html=True)
            try:
                image = Image.open('negative.jpg')
                st.image(image, caption='Risk Status', use_column_width=True)
            except:
                pass
        
        # Health tips
        st.markdown("""
            <div class='info-card'>
                <h4>💡 Cardiovascular Health Recommendations:</h4>
                <ul>
                    <li>Maintain a heart-healthy diet (Mediterranean diet recommended)</li>
                    <li>Exercise regularly (150 minutes of moderate cardio per week)</li>
                    <li>Manage blood pressure and cholesterol levels</li>
                    <li>Avoid smoking and limit alcohol consumption</li>
                    <li>Manage stress through relaxation techniques</li>
                    <li>Get regular health checkups</li>
                </ul>
            </div>
        """, unsafe_allow_html=True)









if selected == 'Parkinsons Prediction':
    st.markdown("""
        <div style='text-align: center; margin-bottom: 30px;'>
            <h1>🧠 Parkinson's Disease Prediction</h1>
            <p style='font-size: 16px; color: #555;'>Analyze neurological health indicators</p>
        </div>
    """, unsafe_allow_html=True)
    st.info("Coming soon with enhanced styling...")


if selected == 'Lung Cancer Prediction':
    st.markdown("""
        <div style='text-align: center; margin-bottom: 30px;'>
            <h1>💨 Lung Cancer Prediction</h1>
            <p style='font-size: 16px; color: #555;'>Assess respiratory health risk</p>
        </div>
    """, unsafe_allow_html=True)
    st.info("Coming soon with enhanced styling...")


if selected == 'Breast Cancer Prediction':
    st.markdown("""
        <div style='text-align: center; margin-bottom: 30px;'>
            <h1>👙 Breast Cancer Prediction</h1>
            <p style='font-size: 16px; color: #555;'>Screen for tumor characteristics</p>
        </div>
    """, unsafe_allow_html=True)
    st.info("Coming soon with enhanced styling...")
    with col2:
        MDVPShimmer_dB = st.number_input("MDVP:Shimmer(dB)")
    with col3:
        Shimmer_APQ3 = st.number_input("Shimmer:APQ3")
    with col1:
        ShimmerAPQ5 = st.number_input("Shimmer:APQ5")
    with col2:
        MDVP_APQ = st.number_input("MDVP:APQ")
    with col3:
        ShimmerDDA = st.number_input("Shimmer:DDA")
    with col1:
        NHR = st.number_input("NHR")
    with col2:
        HNR = st.number_input("HNR")
  
    with col2:
        RPDE = st.number_input("RPDE")
    with col3:
        DFA = st.number_input("DFA")
    with col1:
        spread1 = st.number_input("spread1")
    with col1:
        spread2 = st.number_input("spread2")
    with col3:
        D2 = st.number_input("D2")
    with col1:
        PPE = st.number_input("PPE")

    # code for prediction
    parkinson_dig = ''
    
    # button
    if st.button("Parkinson test result"):
        parkinson_prediction=[[]]
        # change the parameters according to the model
        parkinson_prediction = parkinson_model.predict([[MDVP, MDVPFIZ, MDVPFLO, MDVPJITTER, MDVPJitterAbs, MDVPRAP, MDVPPPQ, JitterDDP, MDVPShimmer,MDVPShimmer_dB, Shimmer_APQ3, ShimmerAPQ5, MDVP_APQ, ShimmerDDA, NHR, HNR,  RPDE, DFA, spread1, spread2, D2, PPE]])

        if parkinson_prediction[0] == 1:
            parkinson_dig = 'we are really sorry to say but it seems like you have Parkinson disease'
            image = Image.open('positive.jpg')
            st.image(image, caption='')
        else:
            parkinson_dig = "Congratulation , You don't have Parkinson disease"
            image = Image.open('negative.jpg')
            st.image(image, caption='')
        st.success(name+' , ' + parkinson_dig)



# Load the dataset
lung_cancer_data = pd.read_csv('data/lung_cancer.csv')

# Convert 'M' to 0 and 'F' to 1 in the 'GENDER' column
lung_cancer_data['GENDER'] = lung_cancer_data['GENDER'].map({'M': 'Male', 'F': 'Female'})

# Lung Cancer prediction page
if selected == 'Lung Cancer Prediction':
    st.title("Lung Cancer Prediction")
    image = Image.open('h.png')
    st.image(image, caption='Lung Cancer Prediction')

    # Columns
    # No inputs from the user
    name = st.text_input("Name:")
    col1, col2, col3 = st.columns(3)

    with col1:
        gender = st.selectbox("Gender:", lung_cancer_data['GENDER'].unique())
    with col2:
        age = st.number_input("Age")
    with col3:
        smoking = st.selectbox("Smoking:", ['NO', 'YES'])
    with col1:
        yellow_fingers = st.selectbox("Yellow Fingers:", ['NO', 'YES'])

    with col2:
        anxiety = st.selectbox("Anxiety:", ['NO', 'YES'])
    with col3:
        peer_pressure = st.selectbox("Peer Pressure:", ['NO', 'YES'])
    with col1:
        chronic_disease = st.selectbox("Chronic Disease:", ['NO', 'YES'])

    with col2:
        fatigue = st.selectbox("Fatigue:", ['NO', 'YES'])
    with col3:
        allergy = st.selectbox("Allergy:", ['NO', 'YES'])
    with col1:
        wheezing = st.selectbox("Wheezing:", ['NO', 'YES'])

    with col2:
        alcohol_consuming = st.selectbox("Alcohol Consuming:", ['NO', 'YES'])
    with col3:
        coughing = st.selectbox("Coughing:", ['NO', 'YES'])
    with col1:
        shortness_of_breath = st.selectbox("Shortness of Breath:", ['NO', 'YES'])

    with col2:
        swallowing_difficulty = st.selectbox("Swallowing Difficulty:", ['NO', 'YES'])
    with col3:
        chest_pain = st.selectbox("Chest Pain:", ['NO', 'YES'])

    # Code for prediction
    cancer_result = ''

    # Button
    if st.button("Predict Lung Cancer"):
        # Create a DataFrame with user inputs
        user_data = pd.DataFrame({
            'GENDER': [gender],
            'AGE': [age],
            'SMOKING': [smoking],
            'YELLOW_FINGERS': [yellow_fingers],
            'ANXIETY': [anxiety],
            'PEER_PRESSURE': [peer_pressure],
            'CHRONICDISEASE': [chronic_disease],
            'FATIGUE': [fatigue],
            'ALLERGY': [allergy],
            'WHEEZING': [wheezing],
            'ALCOHOLCONSUMING': [alcohol_consuming],
            'COUGHING': [coughing],
            'SHORTNESSOFBREATH': [shortness_of_breath],
            'SWALLOWINGDIFFICULTY': [swallowing_difficulty],
            'CHESTPAIN': [chest_pain]
        })

        # Map string values to numeric
        user_data.replace({'NO': 1, 'YES': 2}, inplace=True)

        # Strip leading and trailing whitespaces from column names
        user_data.columns = user_data.columns.str.strip()

        # Convert columns to numeric where necessary
        numeric_columns = ['AGE', 'FATIGUE', 'ALLERGY', 'ALCOHOLCONSUMING', 'COUGHING', 'SHORTNESSOFBREATH']
        user_data[numeric_columns] = user_data[numeric_columns].apply(pd.to_numeric, errors='coerce')

        # Perform prediction
        cancer_prediction = lung_cancer_model.predict(user_data)

        # Display result
        if cancer_prediction[0] == 'YES':
            cancer_result = "The model predicts that there is a risk of Lung Cancer."
            image = Image.open('positive.jpg')
            st.image(image, caption='')
        else:
            cancer_result = "The model predicts no significant risk of Lung Cancer."
            image = Image.open('negative.jpg')
            st.image(image, caption='')

        st.success(name + ', ' + cancer_result)




# Liver prediction page
if selected == 'Liver prediction':  # pagetitle
    st.title("Liver disease prediction")
    image = Image.open('liver.jpg')
    st.image(image, caption='Liver disease prediction.')
    # columns
    # no inputs from the user
# st.write(info.astype(int).info())
    name = st.text_input("Name:")
    col1, col2, col3 = st.columns(3)

    with col1:
        Sex=0
        display = ("male", "female")
        options = list(range(len(display)))
        value = st.selectbox("Gender", options, format_func=lambda x: display[x])
        if value == "male":
            Sex = 0
        elif value == "female":
            Sex = 1
    with col2:
        age = st.number_input("Entre your age") # 2 
    with col3:
        Total_Bilirubin = st.number_input("Entre your Total_Bilirubin") # 3
    with col1:
        Direct_Bilirubin = st.number_input("Entre your Direct_Bilirubin")# 4

    with col2:
        Alkaline_Phosphotase = st.number_input("Entre your Alkaline_Phosphotase") # 5
    with col3:
        Alamine_Aminotransferase = st.number_input("Entre your Alamine_Aminotransferase") # 6
    with col1:
        Aspartate_Aminotransferase = st.number_input("Entre your Aspartate_Aminotransferase") # 7
    with col2:
        Total_Protiens = st.number_input("Entre your Total_Protiens")# 8
    with col3:
        Albumin = st.number_input("Entre your Albumin") # 9
    with col1:
        Albumin_and_Globulin_Ratio = st.number_input("Entre your Albumin_and_Globulin_Ratio") # 10 
    # code for prediction
    liver_dig = ''

    # button
    if st.button("Liver test result"):
        liver_prediction=[[]]
        liver_prediction = liver_model.predict([[Sex,age,Total_Bilirubin,Direct_Bilirubin,Alkaline_Phosphotase,Alamine_Aminotransferase,Aspartate_Aminotransferase,Total_Protiens,Albumin,Albumin_and_Globulin_Ratio]])

        # after the prediction is done if the value in the list at index is 0 is 1 then the person is diabetic
        if liver_prediction[0] == 1:
            image = Image.open('positive.jpg')
            st.image(image, caption='')
            liver_dig = "we are really sorry to say but it seems like you have liver disease."
        else:
            image = Image.open('negative.jpg')
            st.image(image, caption='')
            liver_dig = "Congratulation , You don't have liver disease."
        st.success(name+' , ' + liver_dig)






# Hepatitis prediction page
if selected == 'Hepatitis prediction':
    st.title("Hepatitis Prediction")
    image = Image.open('h.png')
    st.image(image, caption='Hepatitis Prediction')

    # Columns
    # No inputs from the user
    name = st.text_input("Name:")
    col1, col2, col3 = st.columns(3)

    with col1:
        age = st.number_input("Enter your age")  # 2
    with col2:
        sex = st.selectbox("Gender", ["Male", "Female"])
        sex = 1 if sex == "Male" else 2
    with col3:
        total_bilirubin = st.number_input("Enter your Total Bilirubin")  # 3

    with col1:
        direct_bilirubin = st.number_input("Enter your Direct Bilirubin")  # 4
    with col2:
        alkaline_phosphatase = st.number_input("Enter your Alkaline Phosphatase")  # 5
    with col3:
        alamine_aminotransferase = st.number_input("Enter your Alamine Aminotransferase")  # 6

    with col1:
        aspartate_aminotransferase = st.number_input("Enter your Aspartate Aminotransferase")  # 7
    with col2:
        total_proteins = st.number_input("Enter your Total Proteins")  # 8
    with col3:
        albumin = st.number_input("Enter your Albumin")  # 9

    with col1:
        albumin_and_globulin_ratio = st.number_input("Enter your Albumin and Globulin Ratio")  # 10

    with col2:
        your_ggt_value = st.number_input("Enter your GGT value")  # Add this line
    with col3:
        your_prot_value = st.number_input("Enter your PROT value")  # Add this line

    # Code for prediction
    hepatitis_result = ''

    # Button
    if st.button("Predict Hepatitis"):
        # Create a DataFrame with user inputs
        user_data = pd.DataFrame({
            'Age': [age],
            'Sex': [sex],
            'ALB': [total_bilirubin],  # Correct the feature name
            'ALP': [direct_bilirubin],  # Correct the feature name
            'ALT': [alkaline_phosphatase],  # Correct the feature name
            'AST': [alamine_aminotransferase],
            'BIL': [aspartate_aminotransferase],  # Correct the feature name
            'CHE': [total_proteins],  # Correct the feature name
            'CHOL': [albumin],  # Correct the feature name
            'CREA': [albumin_and_globulin_ratio],  # Correct the feature name
            'GGT': [your_ggt_value],  # Replace 'your_ggt_value' with the actual value
            'PROT': [your_prot_value]  # Replace 'your_prot_value' with the actual value
        })

        # Perform prediction
        hepatitis_prediction = hepatitis_model.predict(user_data)
        # Display result
        if hepatitis_prediction[0] == 1:
            hepatitis_result = "We are really sorry to say but it seems like you have Hepatitis."
            image = Image.open('positive.jpg')
            st.image(image, caption='')
        else:
            hepatitis_result = 'Congratulations, you do not have Hepatitis.'
            image = Image.open('negative.jpg')
            st.image(image, caption='')

        st.success(name + ', ' + hepatitis_result)











# jaundice prediction page
if selected == 'Jaundice prediction':  # pagetitle
    st.title("Jaundice disease prediction")
    image = Image.open('j.jpg')
    st.image(image, caption='Jaundice disease prediction')
    # columns
    # no inputs from the user
# st.write(info.astype(int).info())
    name = st.text_input("Name:")
    col1, col2, col3 = st.columns(3)

    with col1:
        age = st.number_input("Entre your age   ") # 2 
    with col2:
        Sex=0
        display = ("male", "female")
        options = list(range(len(display)))
        value = st.selectbox("Gender", options, format_func=lambda x: display[x])
        if value == "male":
            Sex = 0
        elif value == "female":
            Sex = 1
    with col3:
        Total_Bilirubin = st.number_input("Entre your Total_Bilirubin") # 3
    with col1:
        Direct_Bilirubin = st.number_input("Entre your Direct_Bilirubin")# 4

    with col2:
        Alkaline_Phosphotase = st.number_input("Entre your Alkaline_Phosphotase") # 5
    with col3:
        Alamine_Aminotransferase = st.number_input("Entre your Alamine_Aminotransferase") # 6
    with col1:
        Total_Protiens = st.number_input("Entre your Total_Protiens")# 8
    with col2:
        Albumin = st.number_input("Entre your Albumin") # 9 
    # code for prediction
    jaundice_dig = ''

    # button
    if st.button("Jaundice test result"):
        jaundice_prediction=[[]]
        jaundice_prediction = jaundice_model.predict([[age,Sex,Total_Bilirubin,Direct_Bilirubin,Alkaline_Phosphotase,Alamine_Aminotransferase,Total_Protiens,Albumin]])

        # after the prediction is done if the value in the list at index is 0 is 1 then the person is diabetic
        if jaundice_prediction[0] == 1:
            image = Image.open('positive.jpg')
            st.image(image, caption='')
            jaundice_dig = "we are really sorry to say but it seems like you have Jaundice."
        else:
            image = Image.open('negative.jpg')
            st.image(image, caption='')
            jaundice_dig = "Congratulation , You don't have Jaundice."
        st.success(name+' , ' + jaundice_dig)












from sklearn.preprocessing import LabelEncoder
import joblib


# Chronic Kidney Disease Prediction Page
if selected == 'Chronic Kidney prediction':
    st.title("Chronic Kidney Disease Prediction")
    # Add the image for Chronic Kidney Disease prediction if needed
    name = st.text_input("Name:")
    # Columns
    # No inputs from the user
    col1, col2, col3 = st.columns(3)

    with col1:
        age = st.slider("Enter your age", 1, 100, 25)  # 2
    with col2:
        bp = st.slider("Enter your Blood Pressure", 50, 200, 120)  # Add your own ranges
    with col3:
        sg = st.slider("Enter your Specific Gravity", 1.0, 1.05, 1.02)  # Add your own ranges

    with col1:
        al = st.slider("Enter your Albumin", 0, 5, 0)  # Add your own ranges
    with col2:
        su = st.slider("Enter your Sugar", 0, 5, 0)  # Add your own ranges
    with col3:
        rbc = st.selectbox("Red Blood Cells", ["Normal", "Abnormal"])
        rbc = 1 if rbc == "Normal" else 0

    with col1:
        pc = st.selectbox("Pus Cells", ["Normal", "Abnormal"])
        pc = 1 if pc == "Normal" else 0
    with col2:
        pcc = st.selectbox("Pus Cell Clumps", ["Present", "Not Present"])
        pcc = 1 if pcc == "Present" else 0
    with col3:
        ba = st.selectbox("Bacteria", ["Present", "Not Present"])
        ba = 1 if ba == "Present" else 0

    with col1:
        bgr = st.slider("Enter your Blood Glucose Random", 50, 200, 120)  # Add your own ranges
    with col2:
        bu = st.slider("Enter your Blood Urea", 10, 200, 60)  # Add your own ranges
    with col3:
        sc = st.slider("Enter your Serum Creatinine", 0, 10, 3)  # Add your own ranges

    with col1:
        sod = st.slider("Enter your Sodium", 100, 200, 140)  # Add your own ranges
    with col2:
        pot = st.slider("Enter your Potassium", 2, 7, 4)  # Add your own ranges
    with col3:
        hemo = st.slider("Enter your Hemoglobin", 3, 17, 12)  # Add your own ranges

    with col1:
        pcv = st.slider("Enter your Packed Cell Volume", 20, 60, 40)  # Add your own ranges
    with col2:
        wc = st.slider("Enter your White Blood Cell Count", 2000, 20000, 10000)  # Add your own ranges
    with col3:
        rc = st.slider("Enter your Red Blood Cell Count", 2, 8, 4)  # Add your own ranges

    with col1:
        htn = st.selectbox("Hypertension", ["Yes", "No"])
        htn = 1 if htn == "Yes" else 0
    with col2:
        dm = st.selectbox("Diabetes Mellitus", ["Yes", "No"])
        dm = 1 if dm == "Yes" else 0
    with col3:
        cad = st.selectbox("Coronary Artery Disease", ["Yes", "No"])
        cad = 1 if cad == "Yes" else 0

    with col1:
        appet = st.selectbox("Appetite", ["Good", "Poor"])
        appet = 1 if appet == "Good" else 0
    with col2:
        pe = st.selectbox("Pedal Edema", ["Yes", "No"])
        pe = 1 if pe == "Yes" else 0
    with col3:
        ane = st.selectbox("Anemia", ["Yes", "No"])
        ane = 1 if ane == "Yes" else 0

    # Code for prediction
    kidney_result = ''

    # Button
    if st.button("Predict Chronic Kidney Disease"):
        # Create a DataFrame with user inputs
        user_input = pd.DataFrame({
            'age': [age],
            'bp': [bp],
            'sg': [sg],
            'al': [al],
            'su': [su],
            'rbc': [rbc],
            'pc': [pc],
            'pcc': [pcc],
            'ba': [ba],
            'bgr': [bgr],
            'bu': [bu],
            'sc': [sc],
            'sod': [sod],
            'pot': [pot],
            'hemo': [hemo],
            'pcv': [pcv],
            'wc': [wc],
            'rc': [rc],
            'htn': [htn],
            'dm': [dm],
            'cad': [cad],
            'appet': [appet],
            'pe': [pe],
            'ane': [ane]
        })

        # Perform prediction
        kidney_prediction = chronic_disease_model.predict(user_input)
        # Display result
        if kidney_prediction[0] == 1:
            image = Image.open('positive.jpg')
            st.image(image, caption='')
            kidney_prediction_dig = "we are really sorry to say but it seems like you have kidney disease."
        else:
            image = Image.open('negative.jpg')
            st.image(image, caption='')
            kidney_prediction_dig = "Congratulation , You don't have kidney disease."
        st.success(name+' , ' + kidney_prediction_dig)



# Breast Cancer Prediction Page
if selected == 'Breast Cancer Prediction':
    st.title("Breast Cancer Prediction")
    name = st.text_input("Name:")
    # Columns
    # No inputs from the user
    col1, col2, col3 = st.columns(3)

    with col1:
        radius_mean = st.slider("Enter your Radius Mean", 6.0, 30.0, 15.0)
        texture_mean = st.slider("Enter your Texture Mean", 9.0, 40.0, 20.0)
        perimeter_mean = st.slider("Enter your Perimeter Mean", 43.0, 190.0, 90.0)

    with col2:
        area_mean = st.slider("Enter your Area Mean", 143.0, 2501.0, 750.0)
        smoothness_mean = st.slider("Enter your Smoothness Mean", 0.05, 0.25, 0.1)
        compactness_mean = st.slider("Enter your Compactness Mean", 0.02, 0.3, 0.15)

    with col3:
        concavity_mean = st.slider("Enter your Concavity Mean", 0.0, 0.5, 0.2)
        concave_points_mean = st.slider("Enter your Concave Points Mean", 0.0, 0.2, 0.1)
        symmetry_mean = st.slider("Enter your Symmetry Mean", 0.1, 1.0, 0.5)

    with col1:
        fractal_dimension_mean = st.slider("Enter your Fractal Dimension Mean", 0.01, 0.1, 0.05)
        radius_se = st.slider("Enter your Radius SE", 0.1, 3.0, 1.0)
        texture_se = st.slider("Enter your Texture SE", 0.2, 2.0, 1.0)

    with col2:
        perimeter_se = st.slider("Enter your Perimeter SE", 1.0, 30.0, 10.0)
        area_se = st.slider("Enter your Area SE", 6.0, 500.0, 150.0)
        smoothness_se = st.slider("Enter your Smoothness SE", 0.001, 0.03, 0.01)

    with col3:
        compactness_se = st.slider("Enter your Compactness SE", 0.002, 0.2, 0.1)
        concavity_se = st.slider("Enter your Concavity SE", 0.0, 0.05, 0.02)
        concave_points_se = st.slider("Enter your Concave Points SE", 0.0, 0.03, 0.01)

    with col1:
        symmetry_se = st.slider("Enter your Symmetry SE", 0.1, 1.0, 0.5)
        fractal_dimension_se = st.slider("Enter your Fractal Dimension SE", 0.01, 0.1, 0.05)

    with col2:
        radius_worst = st.slider("Enter your Radius Worst", 7.0, 40.0, 20.0)
        texture_worst = st.slider("Enter your Texture Worst", 12.0, 50.0, 25.0)
        perimeter_worst = st.slider("Enter your Perimeter Worst", 50.0, 250.0, 120.0)

    with col3:
        area_worst = st.slider("Enter your Area Worst", 185.0, 4250.0, 1500.0)
        smoothness_worst = st.slider("Enter your Smoothness Worst", 0.07, 0.3, 0.15)
        compactness_worst = st.slider("Enter your Compactness Worst", 0.03, 0.6, 0.3)

    with col1:
        concavity_worst = st.slider("Enter your Concavity Worst", 0.0, 0.8, 0.4)
        concave_points_worst = st.slider("Enter your Concave Points Worst", 0.0, 0.2, 0.1)
        symmetry_worst = st.slider("Enter your Symmetry Worst", 0.1, 1.0, 0.5)

    with col2:
        fractal_dimension_worst = st.slider("Enter your Fractal Dimension Worst", 0.01, 0.2, 0.1)

        # Code for prediction
    breast_cancer_result = ''

    # Button
    if st.button("Predict Breast Cancer"):
        # Create a DataFrame with user inputs
        user_input = pd.DataFrame({
            'radius_mean': [radius_mean],
            'texture_mean': [texture_mean],
            'perimeter_mean': [perimeter_mean],
            'area_mean': [area_mean],
            'smoothness_mean': [smoothness_mean],
            'compactness_mean': [compactness_mean],
            'concavity_mean': [concavity_mean],
            'concave points_mean': [concave_points_mean],  # Update this line
            'symmetry_mean': [symmetry_mean],
            'fractal_dimension_mean': [fractal_dimension_mean],
            'radius_se': [radius_se],
            'texture_se': [texture_se],
            'perimeter_se': [perimeter_se],
            'area_se': [area_se],
            'smoothness_se': [smoothness_se],
            'compactness_se': [compactness_se],
            'concavity_se': [concavity_se],
            'concave points_se': [concave_points_se],  # Update this line
            'symmetry_se': [symmetry_se],
            'fractal_dimension_se': [fractal_dimension_se],
            'radius_worst': [radius_worst],
            'texture_worst': [texture_worst],
            'perimeter_worst': [perimeter_worst],
            'area_worst': [area_worst],
            'smoothness_worst': [smoothness_worst],
            'compactness_worst': [compactness_worst],
            'concavity_worst': [concavity_worst],
            'concave points_worst': [concave_points_worst],  # Update this line
            'symmetry_worst': [symmetry_worst],
            'fractal_dimension_worst': [fractal_dimension_worst],
        })

        # Perform prediction
        breast_cancer_prediction = breast_cancer_model.predict(user_input)
        # Display result
        if breast_cancer_prediction[0] == 1:
            image = Image.open('positive.jpg')
            st.image(image, caption='')
            breast_cancer_result = "The model predicts that you have Breast Cancer."
        else:
            image = Image.open('negative.jpg')
            st.image(image, caption='')
            breast_cancer_result = "The model predicts that you don't have Breast Cancer."

        st.success(breast_cancer_result)
