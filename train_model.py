import os
import urllib.request
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import joblib

def main():
    # URL to the raw dataset from Dilip Lingamallu's repository
    data_url = "https://raw.githubusercontent.com/dileep-lingamallu/Heart-Disease-Prediction-Dataset/main/heart.csv"
    csv_filename = "heart.csv"
    
    # 1. Download and load dataset using Pandas
    print("--- Task 1: Data Understanding and Preprocessing ---")
    if not os.path.exists(csv_filename):
        print(f"Downloading dataset from {data_url}...")
        urllib.request.urlretrieve(data_url, csv_filename)
        print("Dataset downloaded successfully.")
    else:
        print("Dataset already exists locally.")
        
    df = pd.read_csv(csv_filename)
    
    # 2. Display the first five records
    print("\n1. First 5 records of the dataset:")
    print(df.head())
    
    # 3. Identify numerical features and target variable
    print("\n2. Features and Target Identification:")
    target_col = 'target'
    features = [col for col in df.columns if col != target_col]
    
    # Numerical features are continuous ones, while the others are categorical/binary
    numerical_features = ['age', 'trestbps', 'chol', 'thalach', 'oldpeak']
    categorical_features = [col for col in features if col not in numerical_features]
    
    print(f"Target Variable: {target_col}")
    print(f"Numerical Features (Continuous): {numerical_features}")
    print(f"Categorical Features: {categorical_features}")
    print(f"Total features count: {len(features)}")
    
    # 4. Check for missing values
    print("\n3. Checking for missing values:")
    missing_info = df.isnull().sum()
    print(missing_info)
    total_missing = missing_info.sum()
    print(f"Total missing values: {total_missing}")
    
    # 5. Split the dataset into 80% training and 20% testing
    X = df[features]
    y = df[target_col]
    
    # Using random_state=42 for reproducibility and stratify to ensure target class balance
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    print(f"\n4. Dataset split complete:")
    print(f"Training set shape (80%): {X_train.shape}")
    print(f"Testing set shape (20%): {X_test.shape}")
    
    # --- Task 2: Model Development ---
    print("\n--- Task 2: Model Development ---")
    print("Training a Random Forest Classifier...")
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    print("Model training complete.")
    
    # Evaluate model
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Model Evaluation (Accuracy Score): {accuracy:.4f} ({accuracy * 100:.2f}%)")
    
    # Save the trained model using Joblib
    model_filename = "model.pkl"
    print(f"Saving the trained model to {model_filename}...")
    joblib.dump(model, model_filename)
    print("Model saved successfully.")

if __name__ == "__main__":
    main()
