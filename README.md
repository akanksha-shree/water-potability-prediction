# 💧 Water Potability Prediction using Machine Learning

An end-to-end Machine Learning project that predicts whether water is **safe (potable)** or **unsafe (non-potable)** based on its physicochemical properties.

The project includes data preprocessing, feature engineering, model training, deployment using **Streamlit** and **FastAPI**, and a user-friendly web interface for real-time predictions.

---

## 🚀 Live Demo

👉 **Live Application:** https://water-potability-predictor-2025.streamlit.app/

## 🚀 Features

- Predicts whether water is potable or non-potable
- Interactive Streamlit web application
- FastAPI REST API for integration with external applications
- KNN Imputer for missing value handling
- Feature engineering for improved model performance
- RobustScaler for feature scaling
- Random Forest Classifier
- Model persistence using Joblib
- Clean and modular project structure

---

## 📸 Application Preview

![Streamlit App](images/streamlit-home.png)

> Replace `streamlit-home.png` with your actual screenshot filename if different.

---

# 📁 Project Structure

```text
Water-Potability-Prediction/
│
├── app.py
├── main.py
├── README.md
├── requirements.txt
├── .gitignore
│
├── src/
│   └── train.py
│
├── data/
│   └── water_potability.csv
│
├── models/
│   ├── best_model.pkl
│   ├── scaler.pkl
│   └── imputer.pkl
│
├── images/
│   └── streamlit-home.png
```

---

# 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Streamlit
- FastAPI
- Uvicorn
- Matplotlib
- Seaborn
- Joblib
- Imbalanced-learn (SMOTE)

---

# ⚙️ Installation

## 1. Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/water-potability-prediction.git

cd water-potability-prediction
```

---

## 2. Create a Virtual Environment

### Windows

```bash
python -m venv venv

venv\Scripts\activate
```

### Linux/macOS

```bash
python3 -m venv venv

source venv/bin/activate
```

---

## 3. Install Dependencies

```bash
pip install -r requirements.txt
```

---

# 🧠 Train the Model

If you want to retrain the model:

```bash
python src/train.py
```

The script automatically:

- Loads the dataset
- Handles missing values
- Performs feature engineering
- Applies SMOTE
- Scales the features
- Trains a Random Forest model
- Evaluates the model
- Saves the trained model

---

# 📊 Model Performance

| Metric | Score |
|---------|------:|
| Accuracy | **66.31%** |
| Precision | **54.94%** |
| Recall | **52.46%** |
| F1 Score | **53.67%** |

> **Note:** This project uses a public water quality dataset for educational purposes. Predictions should not be used as a substitute for laboratory water quality testing.

---

# ▶️ Run the Streamlit App

```bash
streamlit run app.py
```

Open your browser:

```
http://localhost:8501
```

---

# ⚡ Run the FastAPI Server

```bash
python -m uvicorn main:app --reload
```

Open:

```
http://127.0.0.1:8000
```

Interactive API Documentation:

```
http://127.0.0.1:8000/docs
```

---

# 📌 Input Features

The model predicts water potability using:

- pH
- Hardness
- Solids
- Chloramines
- Sulfate
- Conductivity
- Organic Carbon
- Trihalomethanes
- Turbidity

Additional engineered features are generated automatically before prediction.

---

# 🔄 Machine Learning Pipeline

1. Load Dataset
2. Handle Missing Values (KNN Imputer)
3. Feature Engineering
4. Train-Test Split
5. Balance Classes using SMOTE
6. Scale Features using RobustScaler
7. Train Random Forest Classifier
8. Evaluate Model Performance
9. Save Model using Joblib
10. Deploy with Streamlit and FastAPI

---

# 💡 Future Improvements

- Compare multiple ML models (XGBoost, LightGBM, CatBoost)
- Hyperparameter tuning using GridSearchCV
- ROC Curve and AUC evaluation
- Batch CSV prediction
- Docker support
- Cloud deployment

---

# 📄 License

This project is developed for educational and portfolio purposes.

---

## 👩‍💻 Author

**Akanksha**

If you found this project useful, feel free to ⭐ the repository.
