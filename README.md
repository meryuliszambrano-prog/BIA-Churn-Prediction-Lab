# Lab 15 – Customer Churn Prediction in Telecommunications

**Course:** Introduction to AI – Diploma in Business Intelligence Analyst (BIA), Willis College
**Student:** Meryulis Zambrano
**Date:** December 2026

## Project Overview

A telecommunications company is losing customers at a high rate, which causes revenue loss and lower customer satisfaction.
This lab follows the full Machine Learning lifecycle to:

1. Predict which customers are likely to churn.
2. Identify the key factors that influence churn.
3. Recommend targeted retention strategies.
4. Address ethical considerations (fairness, privacy, transparency and consent).

**Type of problem:** supervised learning – binary classification (`Churn`: Yes = 1 / No = 0).

## Dataset

**IBM Telco Customer Churn** – 7,043 customers, 21 columns. The notebook loads it directly from IBM's public GitHub repository, so no download is needed.

| Group | Columns |
|---|---|
| Demographic | `gender`, `SeniorCitizen`, `Partner`, `Dependents` |
| Account / billing | `tenure`, `Contract`, `PaperlessBilling`, `PaymentMethod`, `MonthlyCharges`, `TotalCharges` |
| Services | `PhoneService`, `MultipleLines`, `InternetService`, `OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV`, `StreamingMovies` |
| Target | `Churn` (26.5% of customers churned) |

## Repository Contents

| File | Description |
|---|---|
| `Lab15_Churn_Prediction.ipynb` | Complete Python notebook (Google Colab) |
| `Lab15_Churn_Prediction.pdf` | Notebook exported to PDF with all outputs and charts |
| `Lab15_Final_Report.pdf` | Final report: problem analysis, model results and recommendations |
| `Lab15_Ethical_Analysis.pdf` | Ethical analysis: fairness, privacy, transparency and consent |
| `README.md` | This file |

## ML Lifecycle Steps in the Notebook

| Step | What was done |
|---|---|
| 1. Data collection and loading | Load the CSV with pandas and inspect it |
| Extra: EDA | Churn rate by contract, tenure, internet service and payment method (bar charts) |
| 2. Cleaning and preprocessing | Convert `TotalCharges` to numeric, fill 11 missing values, map `Churn` to 1/0, stratified 80/20 train-test split |
| 3. Encoding and feature engineering | Label encoding, new feature `MonthlyCharges_PerContract`, MinMax scaling (fit on training data only) |
| 4. Model training and evaluation | Random Forest – accuracy, confusion matrix, classification report |
| 5. Feature importance | Impurity-based importance from the Random Forest |
| 6. Model optimization (extra) | Balanced Random Forest and balanced Logistic Regression, compared with ROC-AUC |
| 7. Explainability (extra) | Permutation importance and SHAP (global and per customer) |
| 8. Fairness check (extra) | Recall and flag rate by `gender` and `SeniorCitizen`; model tested without `gender` |
| 9. Deployment and monitoring (extra) | Model saved with `joblib`, customers scored as Low / Medium / High risk, monitoring plan |

## Results

| Model | Accuracy | Precision (churn) | Recall (churn) | F1 (churn) | ROC-AUC |
|---|---|---|---|---|---|
| Random Forest (class code) | 0.787 | 0.628 | 0.487 | 0.548 | 0.821 |
| **Random Forest (balanced) – selected** | 0.763 | 0.537 | **0.767** | **0.632** | 0.840 |
| Logistic Regression (balanced) | 0.745 | 0.513 | 0.781 | 0.619 | 0.845 |

- The class model reached 79% accuracy but caught only **49%** of the customers who churned.
- The balanced Random Forest catches **77%** of churners (287 of 374 in the test set), with a small loss in precision.

## Key Findings

- **Contract type** is the strongest driver: month-to-month customers churn at 42.7% vs 2.8% on two-year contracts.
- **New customers** churn the most: 47.4% in the first 12 months.
- Customers **without Online Security or Tech Support**, with **fiber optic** internet (41.9%) or paying by **electronic check** (45.3%) are at higher risk.
- **Fairness:** no meaningful gender bias was found, and removing `gender` did not change performance (ROC-AUC 0.840). Senior customers are flagged more often, but they also churn more in reality (44.1% vs 23.3%).

## Recommendations

- Offer incentives to move month-to-month customers to 1- or 2-year contracts.
- Create an onboarding program for the first 12 months of service.
- Offer Online Security and Tech Support free or discounted to high-risk customers.
- Review the price and service quality of fiber optic internet.
- Encourage automatic payment methods.
- Score customers monthly and contact High-risk customers first.

## How to Run

1. Open `Lab15_Churn_Prediction.ipynb` in **Google Colab** (or Jupyter Notebook).
2. Click **Runtime → Run all**. The dataset loads automatically from the internet.
3. Libraries used (all pre-installed in Colab): `pandas`, `numpy`, `scikit-learn`, `matplotlib`, `seaborn`, `shap`, `joblib`.
   If SHAP is missing in a local environment, install it with `pip install shap`.

## Tools

Python · Google Colab · pandas · NumPy · scikit-learn · matplotlib · seaborn · SHAP · GitHub

## AI Use Disclosure

AI tools (Claude) were used to support code development, code review, visualizations and report writing.
