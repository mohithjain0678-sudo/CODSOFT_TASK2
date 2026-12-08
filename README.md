# CODSOFT_TASK2
# Credit Card Fraud Detection

Machine learning model that flags fraudulent credit card transactions.
Built as Task 2 of the CodSoft Machine Learning internship.

## Dataset
Credit Card Fraud Detection (Kaggle), fraudTest.csv: about 380,000 transactions, 0.46% fraud.
The file was split 80/20 with stratification.

## Approach
1. Engineered features: hour, day of week, customer age, distance to merchant
2. One-hot encoded transaction category
3. Trained on all fraud rows plus a sample of legitimate rows
4. Evaluated on an untouched test set of 75,985 transactions (348 frauds)
5. Judged by recall and PR-AUC instead of accuracy, because fraud is rare

## Results

| Model | Fraud recall | Fraud precision | PR-AUC |
|---|---|---|---|
| Logistic Regression | 0.753 | 0.032 | 0.139 |
| Decision Tree | 0.928 | 0.120 | 0.385 |
| Random Forest | 0.885 | 0.376 | 0.817 |

Best model: Random Forest (ROC-AUC 0.992). It caught 308 of 348 frauds with 511 false alarms among 75,637 legitimate transactions.

## Run it
1. Download fraudTest.csv from Kaggle
2. Upload it to Colab
3. Run all cells

## Tech
Python, pandas, scikit-learn, seaborn, matplotlib
