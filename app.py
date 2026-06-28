import streamlit as st
import pandas as pd
import numpy as np
import joblib

st.set_page_config(page_title="💧 Water Potability Predictor", page_icon="💧", layout="wide")
st.title("💧 Water Potability Predictor")

@st.cache_resource
def load_models():
    try:
        model = joblib.load("models/best_model.pkl")
        scaler = joblib.load("models/scaler.pkl")
        imputer = joblib.load("models/imputer.pkl")
        return model, scaler, imputer
    except:
        st.error("Models not found. Run `python src/train.py` first.")
        return None, None, None

model, scaler, imputer = load_models()

def add_features(df):
    df = df.copy()
    df['ph_hardness_ratio'] = df['ph'] / (df['Hardness'] + 1)
    df['solids_conductivity_ratio'] = df['Solids'] / (df['Conductivity'] + 1)
    df['chloramines_sulfate'] = df['Chloramines'] * df['Sulfate']
    df['turbidity_organic'] = df['Turbidity'] * df['Organic_carbon']
    df['ph_squared'] = df['ph'] ** 2
    df['log_solids'] = np.log1p(df['Solids'])
    return df

if model is not None:
    st.header("Enter Water Parameters")
    col1, col2 = st.columns(2)
    
    with col1:
        ph = st.slider("pH Level", 0.0, 14.0, 7.0)
        hardness = st.slider("Hardness", 0, 500, 150)
        solids = st.slider("Solids (ppm)", 0, 50000, 20000)
        chloramines = st.slider("Chloramines", 0.0, 10.0, 3.0)
    
    with col2:
        sulfate = st.slider("Sulfate", 0, 500, 250)
        conductivity = st.slider("Conductivity", 0, 2000, 400)
        organic = st.slider("Organic Carbon", 0.0, 30.0, 10.0)
        tri = st.slider("Trihalomethanes", 0.0, 150.0, 60.0)
        turb = st.slider("Turbidity", 0.0, 10.0, 3.5)

    if st.button("🔍 Predict", type="primary"):
        input_data = pd.DataFrame([{
            'ph': ph, 'Hardness': hardness, 'Solids': solids, 'Chloramines': chloramines,
            'Sulfate': sulfate, 'Conductivity': conductivity, 'Organic_carbon': organic,
            'Trihalomethanes': tri, 'Turbidity': turb
        }])
        
        df_imp = pd.DataFrame(imputer.transform(input_data), columns=input_data.columns)
        df_feat = add_features(df_imp)
        X_sc = scaler.transform(df_feat)
        
        pred = model.predict(X_sc)[0]
        prob = model.predict_proba(X_sc)[0][1]
        
        if pred == 1:
            st.success(f"✅ **SAFE TO DRINK** ({prob:.1%} confidence)")
        else:
            st.error(f"❌ **NOT SAFE** ({(1-prob):.1%} unsafe)")