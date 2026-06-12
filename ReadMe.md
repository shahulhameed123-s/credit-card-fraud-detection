# Credit Card Fraud Detection using Machine Learning

## Overview

This project implements an end-to-end Machine Learning pipeline to detect fraudulent credit card transactions using the public Kaggle Credit Card Fraud Detection dataset.

The pipeline includes data preprocessing, feature engineering, handling class imbalance with SMOTE, model training, evaluation, and model serialization.

## Features

* Data preprocessing and cleaning
* Feature engineering

  * Log transformation of transaction amount
  * Standard scaling of transaction time
* Class imbalance handling using SMOTE
* Model training using:

  * Logistic Regression
  * Random Forest
  * XGBoost Classifier
* Performance evaluation using:

  * Confusion Matrix
  * Precision
  * Recall
  * F1-Score
  * ROC-AUC Score
* Save trained model using Joblib
* Model Card and Monitoring Checklist

## Dataset

* Dataset: Credit Card Fraud Detection
* Source: Kaggle
* File Used: `creditcard.csv` or `creditcard.Rdata`

The dataset contains anonymized transaction features (`V1`–`V28`), transaction `Time`, `Amount`, and the target variable `Class`.

* `0` → Legitimate Transaction
* `1` → Fraudulent Transaction

## Technologies Used

* Python
* Pandas
* NumPy
* Scikit-learn
* Imbalanced-learn (SMOTE)
* XGBoost
* Pyreadr
* Joblib
* Google Colab

## Project Workflow

1. Load dataset
2. Perform feature engineering
3. Split training and testing data
4. Handle class imbalance using SMOTE
5. Train Machine Learning models
6. Evaluate model performance
7. Save the best-performing model

## Model Evaluation Metrics

* Accuracy
* Precision
* Recall
* F1 Score
* ROC-AUC Score
* Confusion Matrix

## Model Card

### Model

XGBoost Classifier

### Intended Use

Detect fraudulent credit card transactions.

### Input Features

* V1–V28
* Log_Amount
* Scaled_Time

### Target

* 0 = Legitimate
* 1 = Fraud

### Class Imbalance Handling

SMOTE Oversampling

### Limitations

Fraud patterns change over time, so periodic retraining and monitoring are recommended.

## Monitoring Checklist

* Monitor prediction accuracy
* Monitor precision and recall
* Monitor false positive rate
* Monitor false negative rate
* Detect data drift
* Detect feature drift
* Retrain periodically
* Log model predictions
* Monitor inference latency

## Installation

```bash
pip install -r requirements.txt
```

## Run

Open the notebook in Google Colab or Jupyter Notebook and execute all cells sequentially.

## Author

Shahul Hameed
