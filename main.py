from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import pandas as pd
import numpy as np
from typing import List

app = FastAPI(title="Water Potability Predictor API", version="1.0")

# Load models
model = joblib.load("models/best_model.pkl")
scaler = joblib.load("models/scaler.pkl")
imputer = joblib.load("models/imputer.pkl")

class WaterSample(BaseModel):
    ph: float
    Hardness: float
    Solids: float
    Chloramines: float
    Sulfate: float
    Conductivity: float
    Organic_carbon: float
    Trihalomethanes: float
    Turbidity: float

def add_features(df):
    df = df.copy()
    df['ph_hardness_ratio'] = df['ph'] / (df['Hardness'] + 1)
    df['solids_conductivity_ratio'] = df['Solids'] / (df['Conductivity'] + 1)
    df['chloramines_sulfate'] = df['Chloramines'] * df['Sulfate']
    df['turbidity_organic'] = df['Turbidity'] * df['Organic_carbon']
    df['ph_squared'] = df['ph'] ** 2
    df['log_solids'] = np.log1p(df['Solids'])
    return df

@app.get("/")
def home():
    return {"message": "Water Potability Prediction API is running!"}

@app.post("/predict")
def predict(sample: WaterSample):
    input_data = pd.DataFrame([sample.dict()])
    df_imp = pd.DataFrame(imputer.transform(input_data), columns=input_data.columns)
    df_feat = add_features(df_imp)
    X_sc = scaler.transform(df_feat)
    
    pred = model.predict(X_sc)[0]
    prob = model.predict_proba(X_sc)[0][1]
    
    return {
        "prediction": "Potable" if pred == 1 else "Not Potable",
        "probability_safe": round(float(prob), 4),
        "recommendation": "✅ Safe to drink" if pred == 1 else "❌ Not safe to drink"
    }

@app.post("/batch_predict")
def batch_predict(samples: List[WaterSample]):
    # For batch prediction later
    pass