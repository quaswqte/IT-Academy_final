
from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
import joblib
import json

app = FastAPI(title="Engine Failure Prediction API")

with open('metadata.json', 'r') as f:
    metadata = json.load(f)

model = joblib.load('model.pkl')
scaler = joblib.load('scaler.pkl')

class PredictionRequest(BaseModel):
    engine_id: int
    sensors: dict

class PredictionResponse(BaseModel):
    engine_id: int
    failure_probability: float
    will_fail: bool

@app.post("/predict", response_model=PredictionResponse)
def predict(request: PredictionRequest):
    input_df = pd.DataFrame([request.sensors])
    for col in metadata['features']:
        if col not in input_df.columns:
            input_df[col] = 0
    input_df = input_df[metadata['features']]
    input_scaled = scaler.transform(input_df)
    proba = model.predict_proba(input_scaled)[0, 1]
    return PredictionResponse(
        engine_id=request.engine_id,
        failure_probability=round(proba, 4),
        will_fail=proba > metadata['threshold']
    )

@app.get("/health")
def health():
    return {"status": "ok"}
