# SMS Spam Classifier

End-to-end ML platform project: train, serve, deploy, observe, scale.

## Architecture

```
notebook/train.py → model.pkl → FastAPI → Docker → Helm → K8s
                                      ↓
                              Prometheus ←→ Grafana
                                      ↓
                                   ArgoCD (GitOps)
```

## Structure

```
├── notebook/          ← Training script (5 second run)
├── api/               ← FastAPI serving
│   ├── main.py        ← /predict, /health, /metrics
│   └── model.pkl      ← Trained sklearn pipeline
├── Dockerfile         ← Multi-stage build
├── helm/              ← Helm chart
│   └── templates/
│       ├── deployment.yaml
│       ├── service.yaml
│       └── hpa.yaml
├── k8s/               ← Raw manifests
│   ├── namespace.yaml
│   ├── serviceaccount.yaml
│   ├── role.yaml
│   └── rolebinding.yaml
├── argocd/            ← GitOps manifest
├── monitoring/        ← Grafana dashboard
└── .github/workflows/ ← CI pipeline
```

## Quick Start

```bash
# Train model
python notebook/train.py

# Run locally
pip install -r api/requirements.txt
uvicorn api.main:app --port 8000

# Test
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" \
  -d '{"text": "WINNER! Free iPhone!"}'

# Docker
docker build -t sms-spam-classifier .
docker run -p 8000:8000 sms-spam-classifier

# Deploy on K8s
helm install sms-spam ./helm --namespace sms-spam-classifier --create-namespace

# ArgoCD
kubectl apply -f argocd/application.yaml
```

## Metrics

- `predictions_total{label="spam|ham"}` — prediction count by class
- `prediction_latency_seconds` — histogram for latency
- `http_requests_total{endpoint, method}` — request rate
