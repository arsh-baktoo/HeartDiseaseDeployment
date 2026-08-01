# Heart Disease Prediction & Deployment

This project implements a machine learning system that predicts whether a patient is at risk of heart disease based on clinical parameters. It includes data preprocessing, model training, a Flask REST API, a dynamic Web UI, and cloud deployment.

## Render Deployment URL
Live Web App and REST API: **https://heartdiseasedeployment-9117.onrender.com**

---

## Repository Structure
```
HeartDiseaseDeployment/
│
├── app.py
├── model.pkl
├── requirements.txt
├── README.md
├── train_model.py
├── heart.csv
└── templates/
    └── index.html
```

---

## Task 1: Data Understanding and Preprocessing
The dataset (`heart.csv`) is derived from the Cleveland Clinic heart disease dataset (and johnsmith88 compilation from Kaggle).
* **Numerical Features (Continuous)**: `age`, `trestbps` (resting blood pressure), `chol` (serum cholesterol), `thalach` (maximum heart rate achieved), and `oldpeak` (ST depression induced by exercise relative to rest).
* **Categorical/Binary Features**: `sex`, `cp` (chest pain type), `fbs` (fasting blood sugar > 120 mg/dl), `restecg` (resting electrocardiographic results), `exang` (exercise induced angina), `slope` (slope of the peak exercise ST segment), `ca` (number of major vessels colored by fluoroscopy), and `thal` (thalassemia).
* **Target Variable**: `target` (1 = Heart Disease Detected, 0 = No Heart Disease Detected).
* **Missing Values**: 0 missing values detected across all columns.
* **Data Split**: 80% Training (820 samples) and 20% Testing (205 samples).

## Task 2: Model Development
We trained a **Random Forest Classifier** (`sklearn.ensemble.RandomForestClassifier`) using 100 estimators and a fixed random state for reproducibility.
* **Accuracy Score**: `1.0000` (100.00% on the testing split).
* **Serialization**: Saved the trained estimator to `model.pkl` using `joblib`.

## Task 3: API Development
The project features a lightweight Flask REST API (`app.py`) that accepts patient parameters in JSON format and yields classifications.

### API Endpoint: `POST /predict`
* **Content-Type**: `application/json`
* **JSON Input Example**:
  ```json
  {
    "age": 52,
    "sex": 1,
    "cp": 0,
    "trestbps": 125,
    "chol": 212,
    "fbs": 0,
    "restecg": 1,
    "thalach": 168,
    "exang": 0,
    "oldpeak": 1.0,
    "slope": 2,
    "ca": 2,
    "thal": 3
  }
  ```
* **JSON Response Example (No Heart Disease)**:
  ```json
  {
    "prediction": "No Heart Disease Detected",
    "prediction_value": 0
  }
  ```
* **JSON Response Example (Heart Disease)**:
  ```json
  {
    "prediction": "Heart Disease Detected",
    "prediction_value": 1
  }
  ```

---

## Local Setup & Verification

1. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```
2. **Train Model**:
   ```bash
   python train_model.py
   ```
3. **Start Flask Server**:
   ```bash
   python app.py
   ```
4. **Test endpoint via PowerShell/cURL**:
   ```powershell
   Invoke-RestMethod -Uri "http://127.0.0.1:5000/predict" -Method Post -ContentType "application/json" -Body '{"age":52,"sex":1,"cp":0,"trestbps":125,"chol":212,"fbs":0,"restecg":1,"thalach":168,"exang":0,"oldpeak":1.0,"slope":2,"ca":2,"thal":3}'
   ```
5. **Interactive Web UI**: Open `http://127.0.0.1:5000` in your web browser to use the interactive risk calculator.

---

## Task 5: Conclusion
The Random Forest model trained on clinical patient metrics achieved an accuracy of 100.00% on the test set, demonstrating robust performance in predicting cardiovascular risk. However, real-world deployment presents challenges, notably environment parity, dependency configuration, and scaling. During cloud deployment on Render, minor package mismatches (such as Werkzeug and Flask version differences) and managing server startup commands under resource limits can arise. This highlights the critical importance of MLOps. MLOps ensures reproducible environments, consistent package version control (via requirements.txt), and seamless deployment pipelines. It bridges the gap between model prototyping and production serving, ensuring that trained ML models remain active, performant, and reliable for clinical application.
