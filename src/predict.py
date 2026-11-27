
import pandas as pd
import joblib

# Load trained model
model = joblib.load("models/fraud_detection_model.pkl")

print("Credit Card Fraud Detection")
print("-------------------------")

time = float(input("Enter Time: "))
amount = float(input("Enter Amount: "))

features = {}

for i in range(1, 29):
    features[f"V{i}"] = float(input(f"Enter V{i}: "))

data = {
    "Time": time,
    **features,
    "Amount": amount
}

input_data = pd.DataFrame([data])

prediction = model.predict(input_data)[0]
probability = model.predict_proba(input_data)[0][1]

print("\nPrediction Result")
print("----------------")

if prediction == 1:
    print("Fraudulent Transaction")
else:
    print("Legitimate Transaction")

print(f"Fraud Probability: {probability * 100:.2f}%")
