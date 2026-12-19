# 📉 Customer Churn Predictor

A machine learning web app that predicts which telecom customers are likely to leave, explains the risk factors, and suggests retention actions.

**[Live Demo](YOUR-STREAMLIT-LINK)** | Built with Python, XGBoost and Streamlit

![Prediction result](screenshots/predict.png)

## The Problem

Winning a new customer costs far more than keeping an existing one, but a company can't contact every customer. This project ranks customers by their risk of leaving, so retention offers go to the people who need them most.

## What It Does

- Takes a customer's profile, services and billing details
- Returns a **churn probability** with a Low / Medium / High risk level
- Lists the **risk factors** present and **suggested actions**
- Shows dataset **insights** (churn by contract, tenure, internet service and more)
- Keeps a downloadable **record** of predictions made in the session

## Dataset

[Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) (Kaggle): 7,043 customers, 21 columns. After cleaning, 7,032 rows remained. About 27% of customers churned, so the classes are imbalanced.

## Approach

1. **Cleaning:** converted `TotalCharges` to numeric, dropped 11 incomplete rows, removed `customerID`, encoded the target.
2. **Exploration:** churn is highest for month-to-month contracts, short tenure and higher monthly bills.
3. **Preprocessing:** one-hot encoding, an 80/20 stratified train-test split, feature scaling for Logistic Regression.
4. **Imbalance handling:** class weights (and `scale_pos_weight` for XGBoost).
5. **Models compared:** Logistic Regression, Random Forest, XGBoost.
6. **Deployment:** the XGBoost model is saved with joblib and served through Streamlit.

## Results

| Model | ROC-AUC | Recall (churners) |
|---|---|---|
| Logistic Regression | XX | XX |
| Random Forest | XX | XX |
| XGBoost | XX | XX |

Recall on the churn class is the key metric, because missing a customer who leaves costs more than a false alarm.

## Key Findings

- Month-to-month customers churn far more than customers on one- or two-year contracts.
- Customers in their first year are the most likely to leave.
- Fiber optic customers and electronic check payers show higher churn.

## Screenshots

| Predict | Insights | Records |
|---|---|---|
| ![](screenshots/predict.png) | ![](screenshots/insights.png) | ![](screenshots/records.png) |

## Run Locally

```bash
git clone https://github.com/YOUR-USERNAME/churn-prediction.git
cd churn-prediction
pip install -r requirements.txt
python -m streamlit run app.py
```

## Project Structure

```
churn-prediction/
├── .streamlit/config.toml   # dark theme
├── data/                    # Telco churn dataset
├── model/                   # trained model + column order
├── notebooks/01_eda.ipynb   # cleaning, EDA, training
├── app.py                   # Streamlit web app
└── requirements.txt
```

## Limitations and Future Work

- Trained on a single public dataset, so results may not transfer to other companies.
- Prediction records reset when the page refreshes; a database would make them permanent.
- Planned: SHAP explanations per customer, hyperparameter tuning, and batch prediction from a CSV upload.

## Tech Stack

Python, pandas, scikit-learn, XGBoost, Streamlit, joblib
