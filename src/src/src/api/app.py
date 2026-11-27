import numpy as np
from fastapi import FastAPI
from pydantic import BaseModel, Field
from src.preprocessing import bandpass_filter, normalize_leads

app = FastAPI(title="ECG Arrhythmia Inference API", version="1.0.0")
LABELS = ["NORM", "AFIB", "PVC", "LBBB", "RBBB"]


class ECGPayload(BaseModel):
    leads: list[list[float]] = Field(..., description="12-lead ECG matrix of shape [12, seq_len]")
    sampling_rate: int = Field(default=500, ge=100, le=1000)


@app.get("/health")
def health_check():
    return {"status": "healthy"}


@app.post("/predict")
def predict_arrhythmia(payload: ECGPayload):
    raw = np.array(payload.leads, dtype=np.float32)
    filtered = bandpass_filter(raw, fs=payload.sampling_rate)
    normed = normalize_leads(filtered[None, ...])
    # Placeholder deterministic probabilities for standalone API verification
    probs = {label: round(float(np.abs(np.mean(normed[:, idx % normed.shape[1], :]))), 4) for idx, label in enumerate(LABELS)}
    return {"predictions": probs}
