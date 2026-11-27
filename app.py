from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import pandas as pd
from fastapi.responses import FileResponse

app = FastAPI(title="Heart Disease Prediction API")

# Load the saved model
model = model = joblib.load("heart_disease_model.joblib")
model.load_model("heart_disease_model.cbm")


class PatientData(BaseModel):
    age: int
    sex: str
    blood_pressure: float
    cholesterol: float
    bmi: float
    smoker: str
    diabetes: str
    physical_activity: int
    family_history: str
    stress_level: int



@app.get("/")
def home():
    return FileResponse("static/index.html")

@app.post("/predict")
def predict(data: PatientData):

    patient = pd.DataFrame([{
        "age": data.age,
        "sex": 1 if data.sex.lower() == "male" else 0,
        "blood_pressure": data.blood_pressure,
        "cholesterol": data.cholesterol,
        "bmi": data.bmi,
        "smoker": 1 if data.smoker.lower() == "yes" else 0,
        "diabetes": 1 if data.diabetes.lower() == "yes" else 0,
        "physical_activity": data.physical_activity,
        "family_history": 1 if data.family_history.lower() == "yes" else 0,
        "stress_level": data.stress_level
    }])

    prediction = int(model.predict(patient)[0])

    result = (
        "Heart disease detected"
        if prediction == 1
        else "No heart disease detected"
    )

    return {"prediction": prediction, "result": result}