# PersonalizeRecommender

[![CI](https://github.com/robotjellyzone/Personalized-Recommender-project/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/robotjellyzone/Personalized-Recommender-project/actions/workflows/ci.yml)
![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![JavaScript](https://img.shields.io/badge/JavaScript-ES_modules-F7DF1E?logo=javascript&logoColor=black)
![FastAPI](https://img.shields.io/badge/FastAPI-API-009688?logo=fastapi&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-model-EE4C2C?logo=pytorch&logoColor=white)
![Docker Compose](https://img.shields.io/badge/Docker-Compose-2496ED?logo=docker&logoColor=white)

---

![UI Screenshot](image.png)

A local-first, end-to-end personalized article recommendation platform. It combines an offline two-tower recommendation pipeline with a FastAPI serving layer, a browser frontend, cold-start retrieval, optional Kafka event streaming, an evidence-grounded RAG copilot, and monitoring.

This is an independent portfolio project inspired by publicly described recommendation-system patterns. It is not Netflix's, Meta's, or Uber's implementation and makes no claim to their scale or performance.

## Problem

Build a reusable personalization system that learns user preferences from interaction histories and retrieves/ranks relevant content. The platform also exposes a local AI recommendation copilot that can explain recommendations from structured evidence and a small policy knowledge base.

## Why this problem

Netflix describes a direction toward centralized member-preference learning and reusable embeddings for downstream recommendation applications. Meta describes a multi-stage retrieval/ranking architecture with two-tower retrieval and ANN search. Uber describes two-tower embeddings for scalable recommendation retrieval and reusable features.

Sources:
- Netflix TechBlog: Foundation Model for Personalized Recommendation
- Meta Engineering: Scaling the Instagram Explore recommendations system
- Uber Engineering: Innovative Recommendation Applications Using Two Tower Embeddings

## What it does

- Learns user and article embeddings with a PyTorch two-tower model.
- Retrieves candidates using saved FAISS indexes, with exact NumPy retrieval as a fallback.
- Serves a responsive JavaScript frontend and a FastAPI API.
- Recommends popular and exploratory articles for users without history.
- Finds content neighbors for new or existing articles with Sentence Transformers and a saved FAISS index.
- Provides an optional LangGraph copilot grounded in recommendation evidence and Qdrant documents, with Ollama generation and deterministic fallbacks.
- Emits privacy-conscious interaction and recommendation events to Kafka when enabled.
- Tracks API and recommendation health with Prometheus and Grafana.
- Supports MLflow experiment tracking and optional Airflow-based artifact evaluation.

Core recommendation serving does not retrain models at request time. Kafka, Qdrant, Ollama, MLflow, and Airflow are separate integrations; the core recommendation path uses the saved data and model artifacts.

## DEMO:
---
![Demo](demo.gif)

---
## Prometheus Metrics - Grafana Dashboard
![metrics](image-1.png)

---

## Monitoring - Grafana Dashboard
---
![monitoring](image-2.png)

## Monitoring - MLFlow Dashboard: Model + Copilot Traces
---
![mlflow-traces](image-3.png)

![mlflow-dashboard-traces](image-4.png)

---
## Architecture

```text
Offline
MIND data -> notebooks / CLI evaluation -> user + item embeddings
                                         -> FAISS indexes and reports
                                                       |
                                                       v
Browser -> Nginx frontend -> FastAPI -> recommender -> FAISS / NumPy
                              |             |
                              |             +-> popularity / exploration cold start
                              |             +-> SentenceTransformer / FAISS item cold start
                              |
                              +-> optional Kafka events
                              +-> optional LangGraph -> Qdrant -> Ollama copilot
                              +-> Prometheus metrics -> Grafana

Scheduled quality checks (optional)
Airflow -> validate/evaluate saved artifacts -> run-specific reports

Experiment tracking
Training/evaluation CLI -> MLflow -> PostgreSQL metadata + artifact volume
```

## Detailed Architecture

```text
MIND / fixture data
        |
        v
Data validation -> interaction builder
        |
        v
Two-tower training (PyTorch)
        |
        +--------------------+
        |                    |
        v                    v
user embeddings        item embeddings
        |                    |
        |               ANN retrieval
        |              (FAISS optional)
        |                    |
        +----------+---------+
                   v
             ranking service
                   |
                   v
                FastAPI
                   |
          +--------+----------------------+
          |                               |
          v                               v
   recommendation API       LangGraph AI Copilot
                                      |
                         +------------+-----------+
                         |            |           |
                         v            v           v
                      Qdrant       Ollama      Policies/news
                      vector DB    local LLM   + Kafka aggregates

Observability:
FastAPI -> Prometheus -> Grafana
FastAPI -> structured JSON logs to stdout (Loki/OpenTelemetry shipping is future work)

Experiment tracking (Stages 8 + 11):
training/evaluation CLIs -> MLflow Tracking Server -> PostgreSQL + persistent artifact volume
(Future: scheduled orchestration and automated model promotion)

Streaming (Stages 9 + 11):
FastAPI -> Kafka topics -> manual-commit JSONL sink consumers
                                   |
                                   v
                        category-level event aggregates -> Qdrant
(Future: online user-profile updates)
```

## Dataset

Primary benchmark: Microsoft MIND (Microsoft News Dataset).

Official page:
https://msnews.github.io/

Expected files:

```text
data/mind-small/
  train/news.tsv
  train/behaviors.tsv
  dev/news.tsv
  dev/behaviors.tsv
```

For deterministic CI and local smoke tests, the repository contains a tiny MIND-shaped fixture under `data/fixture/`.

## Repository layout

```text
frontend/                      Browser UI, API client, Nginx and frontend tests
src/personalizerecommender/    API, recommender, ML, RAG, streaming and monitoring
notebooks/                     Data exploration, preparation, training and evaluation
scripts/                       Ten analysis, validation, evaluation and recommendation CLIs
scripts/ops/                   Runtime validation, Kafka, RAG and stack utilities
pipelines/airflow/             Optional Airflow DAG
data/                          MIND inputs, processed data and local event output
models/                        Embeddings, metadata and FAISS indexes
artifacts/                     Evaluation and run reports
monitoring/                    Prometheus and Grafana configuration
docker/                        Supporting service Dockerfiles
docs/                          Architecture, LLD and RAG source documents
```

The Python import package is `personalizerecommender` (under `src/`). The project display name is **PersonalizeRecommender**.

## Requirements

- Python 3.11 or 3.12 (the CI matrix tests both)
- Node.js 20.19+ or 22.12+ for frontend tests
- Docker Compose v2 for container deployment
- Optional: Apache Kafka, Qdrant, Ollama, and downloaded MIND data, depending on the features you run

## Install and test

From the repository root:

```bash
python -m venv .venv
```

Activate the virtual environment:

```bash
# Linux/macOS
source .venv/bin/activate

# Windows PowerShell
.\.venv\Scripts\Activate.ps1
```

Install the project and development dependencies:

```bash
python -m pip install --upgrade pip
pip install -e ".[dev]"
```

Optional dependency groups:

```bash
pip install -e ".[recommendation]"  # FAISS and Sentence Transformers retrieval
pip install -e ".[llm]"             # RAG and local LLM integration
pip install -e ".[streaming]"       # Kafka Python client
pip install -e ".[tracking]"        # MLflow client
```

Airflow dependencies are installed separately in the constrained image under
`docker/airflow`; they are not required by the API or Python package.

Run the backend tests and frontend API-client tests:

```bash
PYTHONPATH=src pytest -q
npm test --prefix frontend
```

The CI workflow additionally runs Ruff, MyPy, JavaScript syntax checks, `pip-audit`, Compose validation, container builds, and Airflow DAG parsing.

## Testing strategy

The test suite checks the recommendation pipeline from data handling through the browser/API boundary:

- **Unit tests:** parsing, preprocessing, negative sampling, model and artifact validation, ranking metrics, and ANN behavior.
- **API contract tests:** endpoint responses, request validation, error handling, request IDs, and Kafka event behavior.
- **Cold-start regression tests:** known/unknown-user recommendations and new-user/new-article behavior, including deterministic paths.
- **Fixture-based tests:** small local inputs keep most tests independent of the full MIND-small dataset.
- **Optional integration tests:** Kafka, RAG/vector-store, and LLM adapters are exercised with test doubles where practical; a live Kafka, Qdrant, or Ollama service is not required for the normal unit-test run.
- **CLI tests:** verify command help and core flows using isolated fixtures or stubs.
- **Frontend tests:** exercise API URL/query construction, request IDs, JSON handling, and error behavior with a mocked `fetch`.
- **Pre-deployment checks:** validate required model/data artifacts, then smoke-test the running API. The smoke test checks liveness, readiness, and known-user recommendations:

  ```bash
  PYTHONPATH=src python scripts/ops/validate_runtime_artifacts.py \
    --data-dir data --models-dir models --artifacts-dir artifacts
  python scripts/ops/smoke_test_stack.py --data-dir data
  ```

- **CI checks:** Python 3.11/3.12 matrix, Ruff, MyPy, pytest with coverage, frontend tests and syntax checks, dependency vulnerability audit, Compose validation, Docker image builds, and Airflow DAG parsing.

## Data and offline artifacts

The notebooks use the MIND-small train and dev folders at:

```text
data/
  MINDsmall_train/
    news.tsv
    behaviors.tsv
  MINDsmall_dev/
    news.tsv
    behaviors.tsv
```

Download MIND-small from the [official Microsoft News Dataset page](https://msnews.github.io/) and place its files in those directories. The project also uses generated processed data and model artifacts; these are not guaranteed to be present in a fresh checkout:

```text
data/processed/
  news.parquet
  train_interactions.parquet
  validation_interactions.parquet
  test_interactions.parquet
  train_history.parquet
  user_to_idx.json
  item_to_idx.json

models/
  user_embeddings.npy
  item_embeddings.npy
  two_tower_metadata.json
  faiss/
    items_hnsw_ip.faiss       # preferred when available
    items_flat_ip.faiss       # optional alternative
  cold_start/
    article_content_embeddings.npy
    article_content.faiss

artifacts/
  # Evaluation reports and metadata
```

Run notebooks 01-06 in order to explore and prepare data, train/evaluate the model, build retrieval indexes, and create cold-start artifacts. Notebook 07 covers LLM reranking experiments and Notebook 08 covers evaluation experiments. Notebooks are exploratory/offline workflows; the API serves saved artifacts and does not train a model per request.

The ten scripts in `scripts/` are validation, inspection, evaluation, benchmarking, cold-start, and recommendation commands. In particular, `scripts/01_validate_data.py` **validates existing saved artifacts; it does not download data or train a model**.

Validate runtime artifacts after generating them:

```bash
PYTHONPATH=src python scripts/ops/validate_runtime_artifacts.py \
  --data-dir data \
  --models-dir models \
  --artifacts-dir artifacts
```

To require both the HNSW retrieval index and the content index used for new-article retrieval:

```bash
PYTHONPATH=src python scripts/ops/validate_runtime_artifacts.py \
  --data-dir data \
  --models-dir models \
  --artifacts-dir artifacts \
  --require-hnsw \
  --require-content-index
```

## Run a recommendation from the CLI

Once the processed data and model artifacts exist:

```bash
PYTHONPATH=src python scripts/10_recommend.py --user-id u1 --k 10
```

Other supported modes include:

```bash
PYTHONPATH=src python scripts/10_recommend.py --user-id u1 --profile --k 10
PYTHONPATH=src python scripts/10_recommend.py --similar-news-id n1 --k 10
PYTHONPATH=src python scripts/10_recommend.py \
  --new-article '{"title":"Open source AI models","category":"technology"}' --k 10
```

New-article and similar-item retrieval require the cold-start Sentence Transformer model and content FAISS artifacts. The first article-studio request in each API process loads the recommender and model, so it can be much slower than later requests. Docker Compose keeps downloaded model files in the `hf-cache` volume, but the model must still be loaded into memory after an API restart.

## Run the API

The API reads `data/`, `models/`, and `artifacts/` from the repository root by default. Override those paths with the actual setting names:

```bash
export PERSONALIZERECOMMENDER_ARTIFACTS=artifacts
export PERSONALIZERECOMMENDER_DATA_DIR=data
export PERSONALIZERECOMMENDER_MODELS_DIR=models
PYTHONPATH=src uvicorn personalizerecommender.api:app --host 127.0.0.1 --port 8000
```

Windows PowerShell equivalent:

```powershell
$env:PERSONALIZERECOMMENDER_ARTIFACTS = "artifacts"
$env:PERSONALIZERECOMMENDER_DATA_DIR = "data"
$env:PERSONALIZERECOMMENDER_MODELS_DIR = "models"
$env:PYTHONPATH = "src"
python -m uvicorn personalizerecommender.api:app --host 127.0.0.1 --port 8000
```

Interactive API documentation: <http://127.0.0.1:8000/docs>

The recommender loads its artifacts lazily on the first `/ready` or recommendation request. `/health` is a liveness check and does not verify artifact readiness.

### API endpoints

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | Liveness and model version |
| GET | `/ready` | Load/check recommendation artifacts |
| GET | `/recommendations/{user_id}?k=10` | Personalized recommendations; unknown users use cold-start fallback |
| GET | `/users/{user_id}/profile` | User-history summary |
| POST | `/recommendations/cold-start/new-user` | Popularity plus exploration |
| POST | `/recommendations/cold-start/new-article` | Content-based recommendations for a new article |
| GET | `/recommendations/similar/{news_id}` | Similar articles from the content index |
| POST | `/events/interactions` | Submit an interaction event to Kafka |
| POST | `/copilot` | Evidence-grounded recommendation explanation |
| GET | `/copilot/health` | Optional Qdrant/Ollama status |
| GET | `/metrics` | Prometheus metrics |

Examples:

Replace the illustrative user/article IDs with IDs from your data. An unknown
user receives cold-start recommendations; the similar-article endpoint requires
an article ID present in the catalog.

```bash
curl http://127.0.0.1:8000/health
curl http://127.0.0.1:8000/ready
curl "http://127.0.0.1:8000/recommendations/u1?k=10"
curl "http://127.0.0.1:8000/users/u1/profile"
curl -X POST http://127.0.0.1:8000/recommendations/cold-start/new-user \
  -H "Content-Type: application/json" \
  -d '{"k":10,"exclude":[]}'
curl -X POST http://127.0.0.1:8000/recommendations/cold-start/new-article \
  -H "Content-Type: application/json" \
  -d '{"title":"Open source AI models are changing software","category":"technology","k":10}'
curl "http://127.0.0.1:8000/recommendations/similar/n1?k=10"
curl -X POST http://127.0.0.1:8000/copilot \
  -H "Content-Type: application/json" \
  -d '{"user_id":"u1","question":"Why were these articles recommended?"}'
curl http://127.0.0.1:8000/metrics
```

## Run the frontend

The frontend is a native JavaScript ES-module SPA. It has no frontend build step or npm runtime dependencies.

Start the API as shown above, then in another terminal run:

```bash
python frontend/dev_server.py \
  --host 127.0.0.1 \
  --port 5173 \
  --api-url http://127.0.0.1:8000
```

Open <http://127.0.0.1:5173>. The development server proxies same-origin `/api/*` requests to FastAPI. The UI supports discovery, profiles, cold-start flows, similar articles, interaction events, copilot chat, and system status.

## Docker Compose

Copy the example environment file and replace placeholder secrets before starting services:

```bash
cp .env.example .env
```

At minimum, set unique values for `GRAFANA_ADMIN_PASSWORD`, `MLFLOW_DB_PASSWORD`, and `EVENT_USER_HASH_SALT`. If using the Airflow orchestration profile, also set its database password and API secret key. Keep `.env` private; only the placeholder `.env.example` belongs in source control.

Validate Compose configuration:

```bash
docker compose config --quiet
```

Start only the core web/API/monitoring services:

```bash
docker compose up --build -d web api prometheus grafana
```

Start all default-profile services (including PostgreSQL/MLflow, Kafka, Qdrant, and Ollama):

```bash
docker compose up --build -d
```

The RAG copilot requires the Qdrant collection to be ingested and the configured Ollama model to be available. Pull the model into the persistent Ollama volume with:

```bash
docker compose --profile bootstrap run --rm ollama-model-pull
```

Default host URLs:

| Service | URL |
|---|---|
| Web UI | <http://127.0.0.1:5173> |
| FastAPI | <http://127.0.0.1:8000> |
| Prometheus | <http://127.0.0.1:9090> |
| Grafana | <http://127.0.0.1:3000> |
| MLflow | <http://127.0.0.1:5000> |
| Kafka host listener | `localhost:29092` |
| Qdrant | <http://127.0.0.1:6333> |
| Ollama | <http://127.0.0.1:11434> |
| Airflow (orchestration profile) | <http://127.0.0.1:8080> |

The Docker Compose ports bind to localhost by default. Kafka is a single-node plaintext development broker; do not expose this topology to an untrusted network.

Useful operational commands:

```bash
docker compose logs -f api
docker compose ps
docker compose down
```

Persistent service data uses named volumes. The API mounts local data, models, and artifacts read-only.

## Optional integrations

### Kafka interaction events

Compose starts Kafka and creates the `user-interactions`, `recommendation-events`, and `dead-letter-events` topics. To run the local JSONL consumers:

```bash
docker compose --profile workers up -d \
  kafka-interactions-consumer kafka-recommendations-consumer
```

Set `KAFKA_EVENTS_ENABLED=true` in `.env` to enable API event publishing. Interaction events are acknowledged only after Kafka confirms delivery; recommendation analytics are best-effort and do not block recommendation responses. User IDs are pseudonymized with HMAC-SHA-256 using `EVENT_USER_HASH_SALT`; raw user IDs are not included in Kafka event envelopes.

Local sink files are written under the `event-data` volume. Compose services connect to Kafka at `kafka:9092`; host-side scripts use the published listener at `localhost:29092`.

### RAG copilot

The repository's policy corpus is in `docs/rag/`. Ingest policies and processed news metadata into Qdrant:

```bash
PYTHONPATH=src python scripts/ops/ingest_rag_documents.py \
  --policy-dir docs/rag \
  --news-path data/processed/news.parquet
```

To include locally consumed event JSONL data when available:

```bash
PYTHONPATH=src python scripts/ops/ingest_rag_documents.py \
  --policy-dir docs/rag \
  --news-path data/processed/news.parquet \
  --events-jsonl data/events/user-interactions.jsonl \
  --events-jsonl data/events/recommendation-events.jsonl
```

The Compose `tools` profile provides a `rag-ingest` service configured to read its mounted policy, news, and event paths. The ingestion path creates aggregate engagement context; it should not be used to index raw per-user histories.

Set `RAG_ENABLED=true` to enable the LangGraph/Qdrant/Ollama path. If optional RAG or LLM services are unavailable, the copilot can return deterministic fallback output; core recommendation serving remains separate.

### MLflow

The default Compose stack runs MLflow with PostgreSQL metadata storage and a persistent artifact volume. Evaluation scripts log runs, and model-backed API routes emit request traces, when `MLFLOW_TRACKING_URI` points to the tracking server. From the host, use `http://127.0.0.1:5000`; Compose services use `http://mlflow:5000`. API traces redact user IDs, article IDs, free-text questions, and titles; inputs retain safe request metadata, while outputs contain only model version, mode/provider, and counts.

For example, with MLflow running:

```bash
export MLFLOW_TRACKING_URI=http://127.0.0.1:5000
PYTHONPATH=src python scripts/03_evaluate_baselines.py \
  --data-dir data \
  --artifacts-dir artifacts \
  --mlflow
```

### Airflow

Airflow is optional and available through the `orchestration` Compose profile. Its `personalizerecommender_daily_artifact_quality` DAG validates and evaluates saved Notebook 01-06 artifacts; it does not retrain models. Run-specific reports are written under `artifacts/airflow/`.

```bash
docker compose --profile orchestration up --build -d
```

## Evaluation

The evaluation utilities report ranking and retrieval measures including AUC, MRR, NDCG, Recall, catalog coverage, and ANN recall/latency. The Airflow DAG runs validation, baseline/two-tower evaluations, retrieval benchmarking, and report consolidation.

Any thresholds used as promotion gates are examples and must be justified by measured results on the target dataset. The small deterministic fixtures are for smoke tests only; do not present fixture metrics as MIND-small performance.

## Monitoring and logs

The API exposes Prometheus metrics at `/metrics`, including:

- `personalizerecommender_requests_total`
- `personalizerecommender_request_latency_seconds`
- `personalizerecommender_errors_total`
- `personalizerecommender_recommendation_requests_total`
- `personalizerecommender_recommendation_latency_seconds`
- `personalizerecommender_app_up`, `personalizerecommender_app_ready`, and `personalizerecommender_app_info`
- Kafka, copilot, RAG, and Ollama metrics when those integrations are used

Prometheus scrapes the API and Grafana provisions a Prometheus datasource and dashboard. API logs are structured JSON written to stdout; the Compose stack does not include Loki or an OpenTelemetry collector.

## CI/CD

GitHub Actions runs on pull requests and pushes to `main`. CI checks Python 3.11 and 3.12, frontend API-client tests and syntax, Ruff, MyPy, pytest, `pip-audit`, Compose configuration, container builds, and Airflow DAG parsing.

The release workflow is configured for version tags (`v*`) and manual runs. Review `.github/workflows/` for the current image-publishing matrix and registry configuration before publishing a release.

## Security notes

- Never commit `.env`, passwords, API keys, or HMAC salts.
- The default Compose host bindings are loopback-only.
- Kafka's local Compose topology uses plaintext and one broker.
- The project does not implement end-user authentication or production authorization.
- Add TLS, authentication, rate limiting, managed secrets, service ACLs, and appropriate data-retention controls before public deployment.

## Further reading

- [Architecture overview](docs/architecture.md)
- [Detailed low-level design and interview guide](docs/LOW_LEVEL_DESIGN.md)
- [Frontend documentation](frontend/README.md)
- [RAG policy documents](docs/rag/)
- [Contribution guide](CONTRIBUTING.md)

