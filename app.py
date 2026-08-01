import os
import joblib
import pandas as pd
from flask import Flask, request, jsonify, render_template

app = Flask(__name__)

# Load the trained model
MODEL_PATH = os.path.join(os.path.dirname(__file__), "model.pkl")
model = joblib.load(MODEL_PATH)

# Feature columns in the exact order expected by the model
FEATURE_COLUMNS = [
    'age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg', 
    'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal'
]

@app.route('/', methods=['GET'])
def home():
    # Render the interactive Web UI
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Check if the input is JSON
        if request.is_json:
            data = request.get_json()
        else:
            # Fallback for form data (from Web UI)
            data = request.form.to_dict()
            
        # Parse and validate features
        features = {}
        for col in FEATURE_COLUMNS:
            if col not in data:
                return jsonify({"error": f"Missing required feature: '{col}'"}), 400
            
            # Cast variables to appropriate types (oldpeak is float, others are numeric)
            val = data[col]
            if col == 'oldpeak':
                features[col] = float(val)
            else:
                features[col] = int(float(val)) # handles float string formats safely
                
        # Convert to DataFrame to maintain feature names and order
        input_df = pd.DataFrame([features], columns=FEATURE_COLUMNS)
        
        # Make prediction (0 or 1)
        prediction_val = int(model.predict(input_df)[0])
        
        # Format response as requested in Task 3
        result_str = "Heart Disease Detected" if prediction_val == 1 else "No Heart Disease Detected"
        
        return jsonify({
            "prediction": result_str,
            "prediction_value": prediction_val
        })
        
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == '__main__':
    # Bind to PORT environment variable for Render, default to 5000 for local testing
    port = int(os.environ.get("PORT", 5000))
    # Render binds to 0.0.0.0
    app.run(host="0.0.0.0", port=port, debug=False)
