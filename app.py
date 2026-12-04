
from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
import joblib

app = FastAPI(title="Customer Churn Prediction API")

# Charger le modèle entraîné
model = joblib.load("classifier.joblib")


class Customer(BaseModel):
    CreditScore: int
    Gender: str
    Age: int
    Tenure: int
    Balance: float
    NumOfProducts: int
    HasCrCard: int
    IsActiveMember: int
    EstimatedSalary: float


@app.get("/")
def home():
    return {"message": "Customer Churn API is running"}


@app.post("/predict")
def predict(customer: Customer):

    gender = 1 if customer.Gender.lower() == "male" else 0

    data = pd.DataFrame([{
        "CreditScore": customer.CreditScore,
        "Gender": gender,
        "Age": customer.Age,
        "Tenure": customer.Tenure,
        "Balance": customer.Balance,
        "NumOfProducts": customer.NumOfProducts,
        "HasCrCard": customer.HasCrCard,
        "IsActiveMember": customer.IsActiveMember,
        "EstimatedSalary": customer.EstimatedSalary
    }])

    prediction = int(model.predict(data)[0])

    return {
        "prediction": prediction,
        "result": "Customer will leave" if prediction == 1
                  else "Customer will stay"
    }
