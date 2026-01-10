# Telco Customer Churn Prediction

### ML-Driven Retention Analytics

An end-to-end machine learning project that predicts customer churn in the telecommunications domain and deploys a **production-ready Flask web application** for real-time churn risk assessment.

This project demonstrates the **complete lifecycle of a machine learning system** — from exploratory data analysis and feature engineering to model training, evaluation, deployment, and environment compatibility management.

---

## Project Overview

Customer churn is a critical challenge in the telecom industry, directly impacting revenue and long-term growth.
This project aims to **identify at-risk customers before they churn**, enabling proactive retention strategies through data-driven insights.

---

## Key Objectives

* Predict customer churn using supervised machine learning
* Identify high-risk customer segments through analytical insights
* Build a reusable, production-ready ML pipeline
* Deploy a real-time churn prediction web application using Flask

---

## Problem Statement

Given historical telecom customer data, predict whether a customer is likely to churn (**Yes / No**) based on:

* Demographics
* Account information
* Contract type
* Billing and payment behavior
* Service usage patterns

---

## Dataset

* **Source:** Telco Customer Churn Dataset
* **Records:** 7,043 customers
* **Features:** 21 (categorical + numerical)
* **Target Variable:** `Churn`

---

## Technologies & Tools

### Programming & Libraries

* Python 3.10
* Pandas 2.2.2
* NumPy 1.24.4
* SciPy 1.9.0
* Scikit-learn 1.6.1
* XGBoost 3.0.5
* CatBoost 1.2.8
* Joblib 1.5.2

### Visualization

* Matplotlib 3.10.0
* Seaborn 0.13.2
* Plotly 5.24.1
* Missingno 0.5.2

### Web & Deployment

* Flask 2.3.0
* HTML, CSS, Bootstrap

---

## Project Structure & Preprocessing

* Scaled numerical features using **StandardScaler**
* Applied consistent preprocessing during training and inference
* Designed pipeline to ensure production reliability

---

## Model Development

### Algorithms Implemented

* Logistic Regression
* Random Forest
* Gradient Boosting
* AdaBoost
* Support Vector Machine (SVM)
* K-Nearest Neighbors (KNN)
* Decision Trees

### Ensemble Learning

* Built a **Voting Classifier** combining:

  * Gradient Boosting
  * Logistic Regression
  * AdaBoost

---

## Model Evaluation

* **Train–Test Split:** Stratified 70–30
* **Evaluation Metrics:**

  * Accuracy
  * Precision
  * Recall
  * F1-Score
  * ROC-AUC
  * Confusion Matrix

**Best Performance:**

* ~**88% ROC-AUC** using ensemble modeling

---

## Deployment – Flask Web Application

* Real-time churn prediction via a web interface
* Interactive form for customer input
* Displays:

  * Churn probability
  * Risk level
  * Prediction confidence
* Ensures identical preprocessing between training and production
* Includes robust error handling and input validation

---

## Environment Setup & Execution

### Create Conda Environment

```bash
conda create --name telco_customer_churn python=3.10 -y
conda activate telco_customer_churn
```

### Install Dependencies

```bash
conda install --file requirements.txt
```

(Optional)

```bash
pip list
```

### Train Models

```bash
python train_model.py
```

### Run Flask App

```bash
python app.py
```

---

## Why Local Retraining?

Models initially trained in Google Colab caused **binary incompatibility issues** (`numpy._core` errors) when loaded locally.

**Solution:**

* Retrained models locally using the same environment
* Ensured full compatibility with NumPy, SciPy, and Scikit-learn
* Eliminated version mismatch and runtime errors

---

## Business Impact

* Enables proactive customer retention
* Supports data-driven marketing and customer support strategies
* Helps reduce churn-related revenue loss
* Scalable architecture for future enhancements

---

## Key Skills Demonstrated

* Data Analysis & Exploratory Data Analysis (EDA)
* Feature Engineering
* Machine Learning & Ensemble Modeling
* Model Evaluation & Optimization
* Flask Web Deployment
* Production Debugging & Environment Management
* Translating business problems into data solutions

---
