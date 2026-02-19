from fastapi import FastAPI
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware
import joblib
import numpy as np

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

reg_model = joblib.load("regression_model.pkl")
clf_model = joblib.load("classification_model.pkl")

class StudentInput(BaseModel):
    study_hours: float
    attendance: float
    previous_marks: float
    assignments: float
    sleep_hours: float

@app.get("/")
def home():
    return {"message": "Student Performance Prediction API Running"}

@app.post("/predict")
def predict(data: StudentInput):
    
    input_data = np.array([[ 
        data.study_hours,
        data.attendance,
        data.previous_marks,
        data.assignments,
        data.sleep_hours
    ]])

    marks = reg_model.predict(input_data)[0]
    result = clf_model.predict(input_data)[0]

    return {
        "Predicted Marks": round(float(marks), 2),
        "Pass": "Yes" if result == 1 else "No"
    }
