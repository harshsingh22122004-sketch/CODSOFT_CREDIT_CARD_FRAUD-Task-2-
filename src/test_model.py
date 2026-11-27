import pandas as pd
import joblib

model = joblib.load("models/fraud_detection_model.pkl")
df = pd.read_csv("data/creditcard.csv")

# Use a real transaction from the dataset
transaction = df.iloc[[0]]

actual_class = transaction["Class"].iloc[0]
input_data = transaction.drop("Class", axis=1)

prediction = model.predict(input_data)[0]
probability = model.predict_proba(input_data)[0][1]

print("Actual Class:", int(actual_class))
print("Predicted Class:", int(prediction))
print(f"Fraud Probability: {probability * 100:.2f}%")

if prediction == actual_class:
    print("Correct Prediction!")
else:
    print("Incorrect Prediction!")
