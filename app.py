from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import pandas as pd
import joblib
import os

app = FastAPI(title="Predictor de supervivencia en el Titanic")

MODEL_PATH = os.environ.get("MODEL_PATH", "model.pkl")

# Cargar modelo al iniciar (NO entrenar aquí)
try:
    model = joblib.load(MODEL_PATH)
except Exception as e:
    model = None
    print(f"ADVERTENCIA: No se pudo cargar el modelo desde {MODEL_PATH}: {e}")

# Esquema de entrada (Pydantic)
class Passenger(BaseModel):
    Pclass: int = Field(..., example=3)
    Sex: str = Field(..., example="male")
    Age: float = Field(..., example=22.0)
    SibSp: int = Field(..., example=1)
    Parch: int = Field(..., example=0)
    Fare: float = Field(..., example=7.25)
    Embarked: str = Field(..., example="S")

@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": model is not None}

@app.post("/predict")
def predict(passenger: Passenger):
    if model is None:
        raise HTTPException(status_code=500, detail="Modelo no cargado (model.pkl).")

    # Normalizaciones suaves (para evitar errores típicos)
    sex = passenger.Sex.strip().lower()
    embarked = passenger.Embarked.strip().upper()

    if sex not in {"male", "female"}:
        raise HTTPException(status_code=400, detail="Sex debe ser 'male' o 'female'.")

    if embarked not in {"S", "C", "Q"}:
        raise HTTPException(status_code=400, detail="Embarked debe ser 'S', 'C' o 'Q'.")

    # DataFrame con los nombres exactos que usaste al entrenar
    df = pd.DataFrame([{
        "Pclass": passenger.Pclass,
        "Sex": sex,
        "Age": passenger.Age,
        "SibSp": passenger.SibSp,
        "Parch": passenger.Parch,
        "Fare": passenger.Fare,
        "Embarked": embarked
    }])

    pred = model.predict(df)[0]
    proba = None
    if hasattr(model, "predict_proba"):
        proba = float(model.predict_proba(df)[:, 1][0])

    return {
        "survived": int(pred),
        "probability_survived": proba
    }
