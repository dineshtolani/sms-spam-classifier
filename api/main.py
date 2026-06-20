import pickle
import time
import os
from fastapi import FastAPI, Request
from pydantic import BaseModel
from prometheus_client import Counter, Histogram, generate_latest, REGISTRY
from prometheus_client import start_http_server as start_metrics_server

model_path = os.path.join(os.path.dirname(__file__), "model.pkl")
with open(model_path, "rb") as f:
    model = pickle.load(f)

app = FastAPI(title="SMS Spam Classifier")

PREDICT_COUNTER = Counter("predictions_total", "Total predictions", ["label"])
LATENCY_HIST = Histogram("prediction_latency_seconds", "Prediction latency")
REQUEST_COUNTER = Counter("http_requests_total", "Total HTTP requests", ["endpoint", "method"])

class PredictionRequest(BaseModel):
    text: str

class PredictionResponse(BaseModel):
    text: str
    label: str
    confidence: float
    latency_ms: float

@app.middleware("http")
async def count_requests(request: Request, call_next):
    REQUEST_COUNTER.labels(endpoint=request.url.path, method=request.method).inc()
    return await call_next(request)

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/predict", response_model=PredictionResponse)
def predict(req: PredictionRequest):
    start = time.time()
    proba = model.predict_proba([req.text])[0]
    pred = int(model.predict([req.text])[0])
    label = "spam" if pred == 1 else "ham"
    confidence = float(max(proba))
    latency = (time.time() - start) * 1000

    PREDICT_COUNTER.labels(label=label).inc()
    LATENCY_HIST.observe(latency / 1000)

    return PredictionResponse(
        text=req.text,
        label=label,
        confidence=round(confidence, 4),
        latency_ms=round(latency, 2)
    )

@app.get("/metrics")
def metrics():
    return generate_latest(REGISTRY)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
