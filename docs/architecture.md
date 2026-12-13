# Architecture

## Online path

1. FastAPI receives user request.
2. User embedding is loaded from the current model artifact.
3. Item embeddings are precomputed offline.
4. Cosine similarity retrieves top candidates.
5. API returns ranked candidates.
6. Prometheus captures latency/request metrics.
7. JSON logs capture structured service events.

## Offline path

1. MIND data is validated.
2. Interactions are parsed.
3. Two-tower model is trained.
4. User/item embeddings are generated.
5. Future impressions are evaluated.
6. Metrics are written to `metrics.json`.
7. Evaluation gate decides promotion.
8. MLflow can track the run.

## Streaming path

Kafka carries user interaction events. A production implementation can consume these events to update an online user profile store without retraining the entire model.

## AI copilot

The copilot is evidence-first:
- retrieve profile
- retrieve recommendations
- retrieve policy evidence
- generate an answer

The LLM does not directly query the database and cannot execute arbitrary commands.
