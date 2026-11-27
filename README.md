# Credit Card Fraud Detection

## Project Overview
This project detects fraudulent credit card transactions using Machine Learning.
A Logistic Regression model is trained on transaction data to classify transactions
as legitimate or fraudulent.

## Internship
CODSOFT Machine Learning Internship

## Technologies Used
- Python
- Pandas
- NumPy
- Scikit-learn
- Joblib

## Dataset
The project uses the Credit Card Fraud Detection dataset containing transactions
with the following features:

- Time
- V1 to V28
- Amount
- Class

The target column is `Class`:
- 0: Legitimate transaction
- 1: Fraudulent transaction

The dataset is highly imbalanced, with significantly fewer fraudulent transactions.

## Machine Learning Model
Logistic Regression is used with:
- StandardScaler for feature scaling
- `class_weight="balanced"` to help handle class imbalance
- Train-test split of 80% training and 20% testing data
- Stratified splitting to preserve the class distribution

## Model Evaluation
The model achieved the following results:

| Metric | Score |
|---|---:|
| Accuracy | 98% |
| ROC-AUC | 0.9721 |
| Fraud Precision | 0.06 |
| Fraud Recall | 0.92 |
| Fraud F1-score | 0.11 |

Note: Accuracy can be misleading for an imbalanced dataset. Fraud precision is
low, meaning many transactions classified as fraud are false positives.

## Project Structure
```text
CODSOFT_CREDIT_CARD_FRAUD-Task-2-/
├── data/
│   └── creditcard.csv
├── models/
│   └── fraud_detection_model.pkl
├── src/
│   ├── train.py
│   ├── predict.py
│   └── test_model.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation

Clone the repository:

```bash
git clone https://github.com/harshsingh22122004-sketch/CODSOFT_CREDIT_CARD_FRAUD-Task-2-.git
cd CODSOFT_CREDIT_CARD_FRAUD-Task-2-
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Download the dataset into the `data` folder:

```bash
mkdir -p data
wget -O data/creditcard.csv "https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv"
```

## Train the Model

```bash
python src/train.py
```

The trained model will be saved as:

```text
models/fraud_detection_model.pkl
```

## Predict a Transaction

```bash
python src/predict.py
```

Enter the transaction's Time, Amount, and V1 to V28 feature values when prompted.

## Test the Model

```bash
python src/test_model.py
```

This tests the model using a transaction from the dataset and compares the
prediction with its actual class.

## Disclaimer
This project is for educational purposes as part of a Machine Learning internship.
It is not intended for production financial fraud detection.
