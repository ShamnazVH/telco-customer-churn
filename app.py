from flask import Flask, render_template, request, jsonify
import pandas as pd
import numpy as np
import joblib
import os
from sklearn.preprocessing import LabelEncoder
import warnings
warnings.filterwarnings('ignore')

app = Flask(__name__)

# Global variables for model and preprocessing
model = None
scaler = None
feature_columns = None

# Define numerical columns (CRITICAL - must match training)
num_cols = ['tenure', 'MonthlyCharges', 'TotalCharges']

def load_model():
    """Load the trained model and preprocessing objects"""
    global model, scaler, feature_columns
    
    try:
        # Load the ensemble model
        model = joblib.load('models/ensemble_voting_model.joblib')
        
        # Load the scaler
        scaler = joblib.load('models/scaler.joblib')
        
        # Load feature columns information
        feature_columns = joblib.load('models/feature_columns.joblib')
        
        print("✅ Model and preprocessing objects loaded successfully")
        return True
    except Exception as e:
        print(f"❌ Error loading model: {str(e)}")
        return False

def object_to_int(dataframe_series):
    """Same encoding function used during training"""
    if dataframe_series.dtype == 'object':
        dataframe_series = LabelEncoder().fit_transform(dataframe_series)
    return dataframe_series

def preprocess_input(data):
    """Preprocess the input data to match training format"""
    try:
        print("📥 Raw input data:", data)
        
        # Create a DataFrame from input data
        input_df = pd.DataFrame([data])
        
        # Convert numerical fields to proper types
        input_df['tenure'] = pd.to_numeric(input_df['tenure'], errors='coerce')
        input_df['MonthlyCharges'] = pd.to_numeric(input_df['MonthlyCharges'], errors='coerce')
        input_df['TotalCharges'] = pd.to_numeric(input_df['TotalCharges'], errors='coerce')
        
        # Check for NaN values in numerical columns
        if input_df[num_cols].isnull().any().any():
            print("❌ NaN values in numerical columns after conversion")
            return None
            
        print("📊 Input data after type conversion:")
        print(input_df.dtypes)
        
        # Apply the same encoding as during training
        input_df = input_df.apply(lambda x: object_to_int(x))
        
        print("🔢 Data after encoding:")
        print(input_df.head())
        
        # Ensure we have all required features in correct order
        missing_features = set(feature_columns['all_features']) - set(input_df.columns)
        if missing_features:
            print(f"❌ Missing features: {missing_features}")
            # Add missing features with default value 0
            for feature in missing_features:
                input_df[feature] = 0
        
        # Reorder columns to match training
        input_df = input_df[feature_columns['all_features']]
        
        print("📋 Final features order:", input_df.columns.tolist())
        
        # Scale numerical features using the trained scaler
        input_df[feature_columns['numerical_columns']] = scaler.transform(
            input_df[feature_columns['numerical_columns']]
        )
        
        print("✅ Preprocessing completed successfully")
        return input_df
        
    except Exception as e:
        print(f"❌ Error in preprocessing: {str(e)}")
        import traceback
        traceback.print_exc()
        return None

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Get form data
        form_data = request.form.to_dict()
        print("🎯 Received prediction request with data:", form_data)
        
        # Preprocess the input
        processed_data = preprocess_input(form_data)
        
        if processed_data is None:
            return jsonify({'error': 'Error in processing input data. Check the console for details.'})
        
        # Make prediction using your trained ensemble model
        prediction = model.predict(processed_data)[0]
        prediction_proba = model.predict_proba(processed_data)[0]
        
        # Interpret results
        churn_status = "Yes" if prediction == 1 else "No"
        confidence = max(prediction_proba) * 100
        confidence_percent = round(confidence, 2)
        
        # Risk level based on confidence
        if confidence > 70:
            risk_level = "High"
        elif confidence > 50:
            risk_level = "Medium"
        else:
            risk_level = "Low"
        
        result = {
            'churn_prediction': churn_status,
            'confidence': confidence_percent,
            'risk_level': risk_level,
            'probability_churn': round(prediction_proba[1] * 100, 2),
            'probability_no_churn': round(prediction_proba[0] * 100, 2)
        }
        
        print(f"🎉 Prediction result: {result}")
        return jsonify(result)
        
    except Exception as e:
        error_msg = f'Prediction error: {str(e)}'
        print(f"❌ {error_msg}")
        import traceback
        traceback.print_exc()
        return jsonify({'error': error_msg})

@app.route('/health')
def health():
    return jsonify({
        'status': 'healthy', 
        'model_loaded': model is not None,
        'scaler_loaded': scaler is not None,
        'feature_columns_loaded': feature_columns is not None
    })

# Load model when starting the app
print("🚀 Loading ML model...")
if load_model():
    print("✅ Flask app ready to serve predictions!")
    print(f"📋 Available features: {feature_columns['all_features']}")
else:
    print("❌ Failed to load model. Check your model files.")

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)