"""FastAPI sentiment service for Roman Urdu.

Loads the fine-tuned XLM-RoBERTa checkpoint at startup and exposes:
  GET  /health  -> service status
  POST /predict -> {text} -> {label, confidence, probabilities}
"""
import sys
import time
from pathlib import Path

import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.preprocessing.clean import clean_light  # noqa: E402

MODEL_DIR = ROOT / "models" / "xlmr_best"
LABELS = ["NEGATIVE", "NEUTRAL", "POSITIVE"]
MAX_LEN = 64

app = FastAPI(title="Roman Urdu Sentiment API", version="0.1.0")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[api] loading model from {MODEL_DIR} on {device}...")
tokenizer = AutoTokenizer.from_pretrained(str(MODEL_DIR))
model = AutoModelForSequenceClassification.from_pretrained(str(MODEL_DIR)).to(device)
model.eval()
print("[api] model ready.")


class PredictIn(BaseModel):
    text: str = Field(..., min_length=1, max_length=2000)


class PredictOut(BaseModel):
    label: str
    confidence: float
    probabilities: dict[str, float]
    latency_ms: float


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "device": str(device),
        "model_dir": str(MODEL_DIR),
        "labels": LABELS,
    }


@app.post("/predict", response_model=PredictOut)
def predict(payload: PredictIn) -> PredictOut:
    text = clean_light(payload.text)
    if not text:
        raise HTTPException(status_code=400, detail="Empty text after cleaning.")
    t0 = time.perf_counter()
    inputs = tokenizer(
        text, truncation=True, max_length=MAX_LEN, return_tensors="pt"
    ).to(device)
    with torch.no_grad():
        logits = model(**inputs).logits[0]
    probs = torch.softmax(logits, dim=-1).cpu().tolist()
    idx = int(torch.argmax(logits).item())
    latency = (time.perf_counter() - t0) * 1000.0
    return PredictOut(
        label=LABELS[idx],
        confidence=float(probs[idx]),
        probabilities={LABELS[i]: float(probs[i]) for i in range(len(LABELS))},
        latency_ms=round(latency, 2),
    )
