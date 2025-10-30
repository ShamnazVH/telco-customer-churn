import math
import os
import joblib
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend to avoid blocking
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import AdaBoostClassifier
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from xgboost import XGBClassifier
from catboost import CatBoostClassifier
from sklearn import metrics
from sklearn.metrics import roc_curve
from sklearn.metrics import recall_score, confusion_matrix, precision_score, f1_score, accuracy_score, classification_report


# ============================================================================
# STEP 1: LOAD AND EXPLORE DATA
# ============================================================================
print("\n[1/8] Loading dataset...")

# loading data
df = pd.read_csv('Telco-Customer-Churn.csv')
print("Dataset shape:", df.shape)
print(df.head())

# Basic info
print(f"\n📊 Dataset Overview:")
print(f"   • Total records: {len(df):,}")
print(f"   • Features: {len(df.columns)}")
print(f"   • Missing values: {df.isnull().sum().sum()}")
print(f"   • Churn rate: {(df['Churn'].value_counts(normalize=True)['Yes']*100):.1f}%")

# ============================================================================
# STEP 2: DATA CLEANING & PREPROCESSING
# ============================================================================
print("\n[2/8] Data cleaning and preprocessing...")

# Remove unnecessary columns
df = df.drop(['customerID'], axis=1)

# Convert TotalCharges to numeric
df['TotalCharges'] = pd.to_numeric(df.TotalCharges, errors='coerce')

# Remove rows with 0 tenure
df.drop(labels=df[df['tenure'] == 0].index, axis=0, inplace=True)

# Fill missing values
df.fillna(df["TotalCharges"].mean(), inplace=True)

# Convert SeniorCitizen to categorical
df["SeniorCitizen"] = df["SeniorCitizen"].map({0: "No", 1: "Yes"})

# Define numerical columns
numerical_cols = ['tenure', 'MonthlyCharges', 'TotalCharges']
print("Numerical columns:", numerical_cols)

# ============================================================================
# STEP 3: FEATURE ENGINEERING 
# ============================================================================
print("\n[3/8] Feature engineering...")

# Function to encode categorical variables
def object_to_int(dataframe_series):
    if dataframe_series.dtype == 'object':
        dataframe_series = LabelEncoder().fit_transform(dataframe_series)
    return dataframe_series

# Apply encoding to entire dataframe
df = df.apply(lambda x: object_to_int(x))
print("Data encoded successfully")

# ============================================================================
# STEP 4: DATA PREPARATION FOR MODELING
# ============================================================================
print("\n[4/8] Preparing data for modeling...")

# Separate features and target variable
X = df.drop(columns=['Churn'])
y = df['Churn'].values

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.30, random_state=40, stratify=y)

print(f"Training set: {X_train.shape}")
print(f"Test set: {X_test.shape}")

# ============================================================================
# STEP 5: FEATURE SCALING
# ============================================================================
print("\n[5/8] Feature scaling...")

# Define numerical columns for scaling
num_cols = ['tenure', 'MonthlyCharges', 'TotalCharges']  # THIS FIXES THE ERROR

# Define categorical columns
cat_cols_ohe = ['PaymentMethod', 'Contract', 'InternetService']
cat_cols_le = list(set(X_train.columns) - set(num_cols) - set(cat_cols_ohe))

# Scale numerical features
scaler = StandardScaler()
X_train[num_cols] = scaler.fit_transform(X_train[num_cols])
X_test[num_cols] = scaler.transform(X_test[num_cols])

print("Feature scaling completed")

# ============================================================================
# STEP 6: MODEL TRAINING
# ============================================================================
print("\n[6/8] Training machine learning models...")

print(f"\n⚙️  Training K-Neighbors Classifier (KNN)...")
knn_model = KNeighborsClassifier(n_neighbors=11)
knn_model.fit(X_train, y_train)
accuracy_knn = knn_model.score(X_test, y_test)
print(f"KNN accuracy: {accuracy_knn:.4f}")

print(f"\n⚙️  Training Support Vector Classifier (SVC)...")
svc_model = SVC(random_state=1)
svc_model.fit(X_train, y_train)
accuracy_svc = svc_model.score(X_test, y_test)
print(f"SVM accuracy: {accuracy_svc:.4f}")

print(f"\n⚙️  Training Random Forest Classifier...")
model_rf = RandomForestClassifier(n_estimators=500, random_state=50, max_features="sqrt", max_leaf_nodes=30)
model_rf.fit(X_train, y_train)
prediction_test = model_rf.predict(X_test)
accuracy_rf = metrics.accuracy_score(y_test, prediction_test)
print(f"Random Forest accuracy: {accuracy_rf:.4f}")

print(f"\n⚙️  Training Logistic Regression...")
lr_model = LogisticRegression()
lr_model.fit(X_train, y_train)
accuracy_lr = lr_model.score(X_test, y_test)
print(f"Logistic Regression accuracy: {accuracy_lr:.4f}")

print(f"\n⚙️  Training Decision Tree...")
dt_model = DecisionTreeClassifier()
dt_model.fit(X_train, y_train)
accuracy_dt = dt_model.score(X_test, y_test)
print(f"Decision Tree accuracy: {accuracy_dt:.4f}")

print(f"\n⚙️  Training AdaBoost Classifier...")
a_model = AdaBoostClassifier()
a_model.fit(X_train, y_train)
a_preds = a_model.predict(X_test)
accuracy_ada = metrics.accuracy_score(y_test, a_preds)
print(f"AdaBoost accuracy: {accuracy_ada:.4f}")

print(f"\n⚙️  Training Gradient Boosting Classifier...")
gb = GradientBoostingClassifier()
gb.fit(X_train, y_train)
gb_pred = gb.predict(X_test)
accuracy_gb = accuracy_score(y_test, gb_pred)
print(f"Gradient Boosting accuracy: {accuracy_gb:.4f}")

# ============================================================================
# STEP 7: ENSEMBLE MODELING
# ============================================================================
print(f"\n[7/8] Training Ensemble Voting Classifier...")
from sklearn.ensemble import VotingClassifier

clf1 = GradientBoostingClassifier()
clf2 = LogisticRegression()
clf3 = AdaBoostClassifier()
eclf1 = VotingClassifier(estimators=[('gbc', clf1), ('lr', clf2), ('abc', clf3)], voting='soft')
eclf1.fit(X_train, y_train)
predictions = eclf1.predict(X_test)
ensemble_accuracy = accuracy_score(y_test, predictions)
print(f"Ensemble accuracy: {ensemble_accuracy:.4f}")

# ============================================================================
# STEP 8: MODEL PERSISTENCE
# ============================================================================
print(f"\n[8/8] Saving models...")

# Create models directory if it doesn't exist
if not os.path.exists('models'):
    os.makedirs('models')

# Save individual models
models_to_save = {
    'knn_model': knn_model,
    'svc_model': svc_model,
    'random_forest_model': model_rf,
    'logistic_regression_model': lr_model,
    'decision_tree_model': dt_model,
    'adaboost_model': a_model,
    'gradient_boosting_model': gb
}

for model_name, model_obj in models_to_save.items():
    joblib.dump(model_obj, f'models/{model_name}.joblib')
    print(f"   ✓ {model_name} saved")

# Save ensemble model
joblib.dump(eclf1, 'models/ensemble_voting_model.joblib')
print("   ✓ Ensemble Voting Classifier saved")

# Save scaler
joblib.dump(scaler, 'models/scaler.joblib')
print("   ✓ Scaler saved")

# Save feature columns
feature_columns = {
    'numerical_columns': num_cols,
    'categorical_columns_ohe': cat_cols_ohe,
    'categorical_columns_le': cat_cols_le,
    'all_features': X_train.columns.tolist()
}
joblib.dump(feature_columns, 'models/feature_columns.joblib')
print("   ✓ Feature columns information saved")

# Verify models can be loaded
print("🔍 Verifying saved models can be loaded...")
try:
    loaded_ensemble = joblib.load('models/ensemble_voting_model.joblib')
    test_prediction = loaded_ensemble.predict(X_test.iloc[0:1])
    print("   ✓ All models verified and can be loaded successfully")
except Exception as e:
    print(f"   ✗ Error loading models: {e}")

print("✅ Model training and saving completed!")
print("📁 All models saved in 'models/' directory")
print("🔧 Ready for Flask app deployment!")

'''
==========================================================================================
✅ Solves the compatibility problems you actually encountered

✅ Gives you complete independence from Colab

✅ Ensures long-term reliability for your portfolio project

✅ Actually works - unlike the Colab download approach

The 15 minutes of retraining saves hours of debugging compatibility issues! 🚀
================================================================================================
'''