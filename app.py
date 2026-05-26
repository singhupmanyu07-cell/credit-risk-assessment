from flask import Flask, render_template, request, jsonify
import joblib
import pandas as pd
import shap
import numpy as np

app = Flask(__name__)

# Load the trained model
try:
    model = joblib.load('model.joblib')
    # Initialize the SHAP explainer
    explainer = shap.TreeExplainer(model)
except Exception as e:
    print(f"Error loading model: {e}")
    model = None
    explainer = None

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if not model or not explainer:
        return jsonify({'error': 'Model is not loaded.'}), 500
        
    try:
        data = request.json
        
        # Extract features in the correct order
        features = ['Payment_History', 'Outstanding_Debts', 'Income_Level', 'Credit_Utilization', 'Loan_History']
        
        # Build the input dataframe
        input_data = pd.DataFrame([{f: float(data.get(f, 0)) for f in features}])
        
        # Make prediction (probability of high risk)
        pred_prob = model.predict_proba(input_data)[0]
        high_risk_prob = pred_prob[1]
        
        # Calculate SHAP values for this specific instance
        shap_values = explainer.shap_values(input_data)
        
        # Random Forest shap_values returns a list of arrays (one per class). 
        # We want the explanation for the positive class (High Risk = index 1).
        if isinstance(shap_values, list):
            shap_vals_high_risk = shap_values[1][0]
        else:
            # Depending on shap version, it might return a 3D array or Explanation object
            # shap.TreeExplainer returns an array of shape (n_samples, n_features, n_classes) for RF
            if len(shap_values.shape) == 3:
                shap_vals_high_risk = shap_values[0, :, 1]
            else:
                # Binary classification might just return one array
                shap_vals_high_risk = shap_values[0]
        
        # Format feature importances
        feature_importance = [
            {'feature': f, 'value': float(v)} 
            for f, v in zip(features, shap_vals_high_risk)
        ]
        
        # Sort by absolute impact
        feature_importance.sort(key=lambda x: abs(x['value']), reverse=True)
        
        return jsonify({
            'high_risk_probability': float(high_risk_prob),
            'risk_level': 'High Risk' if high_risk_prob >= 0.5 else 'Low Risk',
            'feature_importance': feature_importance
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 400

if __name__ == '__main__':
    app.run(debug=True, port=5001)
