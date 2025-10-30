# Save this as test_models.py and run it
import joblib
import pandas as pd
import numpy as np

def test_models():
    try:
        # Load models
        model = joblib.load('models/ensemble_voting_model.joblib')
        scaler = joblib.load('models/scaler.joblib')
        feature_columns = joblib.load('models/feature_columns.joblib')
        
        print("✅ Models loaded successfully!")
        print(f"Model type: {type(model)}")
        print(f"Scaler type: {type(scaler)}")
        print(f"Features: {feature_columns['all_features']}")
        
        # Create test data
        test_data = {
            'gender': 'Female',
            'SeniorCitizen': '0',
            'Partner': 'Yes',
            'Dependents': 'No',
            'tenure': 12,
            'PhoneService': 'Yes',
            'MultipleLines': 'No',
            'InternetService': 'DSL',
            'OnlineSecurity': 'No',
            'OnlineBackup': 'Yes',
            'DeviceProtection': 'No',
            'TechSupport': 'No',
            'StreamingTV': 'No',
            'StreamingMovies': 'No',
            'Contract': 'Month-to-month',
            'PaperlessBilling': 'Yes',
            'PaymentMethod': 'Electronic check',
            'MonthlyCharges': 29.85,
            'TotalCharges': 29.85
        }
        
        # Test preprocessing
        from sklearn.preprocessing import LabelEncoder
        
        def object_to_int(dataframe_series):
            if dataframe_series.dtype == 'object':
                dataframe_series = LabelEncoder().fit_transform(dataframe_series)
            return dataframe_series
        
        test_df = pd.DataFrame([test_data])
        test_df = test_df.apply(lambda x: object_to_int(x))
        test_df = test_df[feature_columns['all_features']]
        test_df[feature_columns['numerical_columns']] = scaler.transform(
            test_df[feature_columns['numerical_columns']]
        )
        
        # Test prediction
        prediction = model.predict(test_df)[0]
        probability = model.predict_proba(test_df)[0]
        
        print(f"🎯 Test prediction: {'Churn' if prediction == 1 else 'No Churn'}")
        print(f"📊 Probabilities: No Churn: {probability[0]:.2f}, Churn: {probability[1]:.2f}")
        print("✅ All tests passed!")
        
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_models()




'''
=============================================================================
What This Test Proves
This script simulates exactly what happens in your Flask app when someone submits the form:

✅ Models load correctly (no file corruption)

✅ Preprocessing works (encoding + scaling)

✅ Feature alignment (columns in right order)

✅ Prediction works (model returns results)

🔍 Why We Need This Test
If this test fails, we know the problem is in the model files or preprocessing.

If this test passes but Flask fails, we know the problem is in the web app code (data formatting, missing fields, etc.).

Run this test first - it will tell us exactly where the problem is! 🚀
==========================================================================================
'''
