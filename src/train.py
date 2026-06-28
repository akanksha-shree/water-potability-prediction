import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import warnings, os, joblib
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler
from sklearn.impute import KNNImputer
from sklearn.metrics import accuracy_score
from sklearn.ensemble import RandomForestClassifier
from imblearn.over_sampling import SMOTE
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score
)

os.makedirs("models", exist_ok=True)

# Load
df = pd.read_csv("data/water_potability.csv")

# Separate features and target BEFORE imputation
X = df.drop('Potability', axis=1)
y = df['Potability']

# Imputer on features only
imputer = KNNImputer(n_neighbors=5)
X_imp = pd.DataFrame(imputer.fit_transform(X), columns=X.columns)

# Feature Engineering
X_imp['ph_hardness_ratio'] = X_imp['ph'] / (X_imp['Hardness'] + 1)
X_imp['solids_conductivity_ratio'] = X_imp['Solids'] / (X_imp['Conductivity'] + 1)
X_imp['chloramines_sulfate'] = X_imp['Chloramines'] * X_imp['Sulfate']
X_imp['turbidity_organic'] = X_imp['Turbidity'] * X_imp['Organic_carbon']
X_imp['ph_squared'] = X_imp['ph'] ** 2
X_imp['log_solids'] = np.log1p(X_imp['Solids'])

# Split + SMOTE + Scale
X_train, X_test, y_train, y_test = train_test_split(X_imp, y, test_size=0.2, random_state=42)
X_res, y_res = SMOTE(random_state=42).fit_resample(X_train, y_train)

scaler = RobustScaler()
X_train_sc = scaler.fit_transform(X_res)

# Train
# ==============================
# Train Model
# ==============================
model = RandomForestClassifier(
    n_estimators=200,
    random_state=42,
    n_jobs=-1
)

model.fit(X_train_sc, y_res)

# ==============================
# Evaluate Model
# ==============================

# Scale test data
X_test_sc = scaler.transform(X_test)

# Predictions
y_pred = model.predict(X_test_sc)

# Metrics
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

print("\n========== MODEL PERFORMANCE ==========")
print(f"Accuracy : {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall   : {recall:.4f}")
print(f"F1 Score : {f1:.4f}")

print("\nConfusion Matrix")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report")
print(classification_report(y_test, y_pred))

# ==============================
# Save Model
# ==============================
joblib.dump(model, "models/best_model.pkl")
joblib.dump(scaler, "models/scaler.pkl")
joblib.dump(imputer, "models/imputer.pkl")

print("\n✅ Models saved successfully!")
print("Now run: streamlit run app.py")