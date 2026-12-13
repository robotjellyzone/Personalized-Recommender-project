# PersonalizeRecommender: Low-Level Design

## Document purpose

This document describes the implemented end-to-end design of the Personalized Recommender project. It covers both the browser frontend and the backend, the offline machine-learning pipeline, online retrieval and ranking, cold start, RAG/LLM copilot behavior, streaming, model tracking, orchestration, monitoring, deployment, testing, security, and operational failure handling.

This is an engineering description of the current repository, not a claim that it has Netflix-, Meta-, or Uber-scale traffic or that it reproduces those companies' proprietary systems.

## 1. Executive summary

PersonalizeRecommender is a production-style, local-first personalized article discovery platform built from Microsoft MIND-shaped data. It combines:

- Offline MIND data preparation and a PyTorch two-tower model
- Precomputed user and item embeddings
- Exact NumPy retrieval or saved FAISS HNSW/flat retrieval
- Popularity and deterministic exploration for new users
- Sentence Transformer and FAISS content retrieval for new articles
- A vanilla JavaScript SPA served by Nginx
- A FastAPI HTTP service
- Optional Kafka user/interaction events
- Optional Qdrant vector retrieval and Ollama generation
- LangGraph orchestration for the evidence-first copilot
- MLflow experiment tracking
- Apache Airflow artifact-quality jobs
- Prometheus and Grafana monitoring
- Docker Compose deployment
- GitHub Actions CI/CD

The main design principle is dependency isolation. Core recommendations can be served from local artifact files even if Kafka, Qdrant, Ollama, MLflow, or external LLM services are unavailable. Optional dependencies fall back safely rather than blocking the recommendation path.

## 2. Goals and non-goals

### 2.1 Goals

- Produce relevant article recommendations for known users
- Provide useful recommendations for unknown users
- Retrieve semantically related catalog items for new articles
- Explain recommendations using observable evidence
- Preserve an audit trail of HTTP requests and recommendation activity
- Separate offline model development from online inference
- Run locally with Docker Compose
- Provide a CI pipeline that validates code, frontend contracts, Docker images, and the Airflow DAG
- Keep public interfaces, data formats, and artifact contracts explicit

### 2.2 Non-goals

- Real-time model training on every request
- Distributed ranking or real-time feature serving
- Production authentication and authorization
- Multi-tenant isolation
- A globally distributed or strongly consistent event pipeline
- A production-grade user account system
- Guaranteed legal or factual correctness of LLM output
- Claims of benchmark performance beyond artifacts actually evaluated

## 3. System context

```text
                        GitHub Actions
                    CI tests, lint, Docker
                              |
                              v
                       GHCR image registry

Browser
  |
  | same-origin /api/*
  v
Nginx SPA gateway
  |
  | reverse proxy
  v
FastAPI recommendation service
  |                 |                 |
  v                 v                 v
Data/models/       Qdrant            Ollama
artifacts files    policy/news RAG   grounded answer
  |
  +--> Kafka producers/events
  |
  +--> Prometheus metrics

Offline and scheduled:
MIND data -> Notebook/CLI pipeline -> embeddings/indexes/artifacts
                                           |
                                           v
                                       MLflow/Airflow
```

External or infrastructure components are optional at runtime unless explicitly enabled. The frontend, API, and core recommender can operate as a standalone stack.

## 4. Repository layout

| Path | Responsibility |
|---|---|
| `frontend/` | Static JavaScript SPA, Nginx configuration, and frontend API contract tests |
| `src/personalizerecommender/` | Backend modules, model loading, APIs, retrieval, RAG, streaming, logging, and metrics |
| `notebooks/01_data_exploration.ipynb` through `notebooks/08_evaluation_experiments.ipynb` | Offline analysis and artifact-generation experiments |
| `scripts/` | Stable command-line entry points for validation, preprocessing, evaluation, retrieval, and recommendations |
| `scripts/ops/` | Operational smoke tests, Kafka utilities, RAG ingestion, and artifact validation |
| `pipelines/airflow/` | Scheduled artifact validation and evaluation DAG |
| `data/` | Source, processed, fixture, and event data |
| `models/` | Saved embeddings, mappings, FAISS indexes, metadata, and cold-start resources |
| `artifacts/` | Evaluation reports and runtime-facing metrics |
| `monitoring/` | Prometheus and Grafana configuration |
| `docker/` | Dockerfiles for supporting services |
| `docs/` | Architecture and operational documentation |
| `.github/workflows/` | CI and release publishing |

## 5. Runtime architecture

### 5.1 Container topology

The Docker Compose configuration contains the following service groups.

| Service group | Services | Purpose |
|---|---|---|
| User-facing | `web`, `api` | SPA and recommendation HTTP API |
| Monitoring | `prometheus`, `grafana` | Metrics collection and dashboards |
| Experiment tracking | `mlflow-db`, `mlflow` | MLflow metadata database and artifact server |
| Streaming | `kafka`, `kafka-init`, Kafka consumers | Event ingestion and local JSONL sinks |
| RAG | `qdrant`, `rag-ingest`, `ollama`, `ollama-model-pull` | Vector knowledge and local generation |
| Orchestration | `airflow-db`, `airflow-init`, `airflow-api-server`, `airflow-scheduler`, `airflow-dag-processor`, `airflow-triggerer` | Scheduled artifact-quality workflows |

The web container exposes port 8080 internally and is published by default on `127.0.0.1:5173`. The API is published on `127.0.0.1:8000`. Monitoring, MLflow, Kafka, Qdrant, Ollama, and Airflow are all loopback-bound by default when Compose publishes host ports.

Profiles isolate expensive or optional infrastructure:

- Core web/API/monitoring services start normally
- `workers` starts Kafka consumers
- `tools` starts RAG ingestion
- `bootstrap` pulls the configured Ollama model
- `orchestration` starts Airflow

## 6. Frontend low-level design

### 6.1 Technology

The frontend is a dependency-free JavaScript ES-module SPA:

- `frontend/index.html` owns the page shell and navigation
- `frontend/js/app.js` owns route state and UI event bindings
- `frontend/js/api.js` owns HTTP communication
- `frontend/js/views.js` renders route-specific HTML
- `frontend/js/ui.js` owns shared escape and toast behavior
- `frontend/styles.css` provides layout and presentation
- `frontend/dev_server.py` provides local development serving
- Nginx provides container serving and same-origin API proxying

The frontend package intentionally has no framework or JavaScript package dependency. Node is used only for contract tests and syntax validation.

### 6.2 Route state

The hash fragment is used as the client-side route:

| Hash | Route | Purpose |
|---|---|---|
| `#discover` | Discover | Personalized recommendations and profile drawer |
| `#new-user` | New audience | Popularity-plus-exploration cold start |
| `#article-lab` | Article studio | New article content retrieval |
| `#similar` | Similar stories | Existing article content neighbors |
| `#copilot` | AI copilot | Evidence-grounded chat |
| `#system` | System health | Health, readiness, RAG/LLM state, and metrics |

State is held in a single in-memory `state` object in `app.js`. It is not persisted across refreshes. Search inputs and chat messages are client-session state. This is acceptable for a demo but would need browser storage or a backend session model for a production multi-device experience.

### 6.3 API client behavior

`frontend/js/api.js` defines the API base as `PERSONALIZERECOMMENDER_API_BASE` when explicitly supplied by the page, otherwise `/api`.

The Nginx reverse proxy maps:

```text
/api/recommendations/u1?k=10
         ->
http://api:8000/recommendations/u1?k=10
```

The proxy strips `/api/` before forwarding.

Every frontend request gets an `X-Request-ID`:

1. Use the browser `crypto.randomUUID()` implementation when available
2. Otherwise generate `web-<timestamp>-<random>`
3. Send it to FastAPI
4. Display or correlate it in frontend errors

The API client:

- Sets JSON content type for bodies
- JSON-decodes JSON responses
- Throws `ApiError` for non-2xx responses
- Returns a `{ data, requestId, status }` wrapper for successful calls
- Converts network failures to status `0`
- Never displays raw server payload data as trusted HTML without escaping

### 6.4 Main frontend flows

#### Personalized discovery

```text
User enters user_id and k
  -> POST-independent GET /api/recommendations/{user_id}?k=N
  -> receive mode/count/recommendations
  -> render article cards
  -> optionally open profile drawer
  -> optionally record save/share/click event
```

Article-open and save/share interactions call `/api/events/interactions`. The click link is asynchronous and its failure is logged to the browser console; it does not block opening the article.

#### New-user flow

```text
Visitor submits k/exclusion IDs
  -> POST /api/recommendations/cold-start/new-user
  -> backend selects popularity and deterministic exploration
  -> frontend renders starter feed
```

#### New-article flow

```text
User submits title/category/k
  -> POST /api/recommendations/cold-start/new-article
  -> backend encodes query text
  -> saved content index finds neighbors
  -> backend applies popularity hybrid
  -> frontend renders results
```

#### Similar-item flow

```text
User enters a news_id
  -> GET /api/recommendations/similar/{news_id}?k=N
  -> backend retrieves existing article metadata
  -> backend treats article title/category as the content query
  -> backend removes the source item
```

#### Copilot flow

```text
User enters user_id/question
  -> POST /api/copilot
  -> frontend appends user message
  -> backend returns answer/evidence/sources/provider
  -> frontend appends assistant message
  -> no personal or raw event data is sent to the browser except backend evidence
```

#### System status flow

Every 45 seconds and on explicit refresh, the SPA uses `Promise.allSettled` to call:

- `/api/health`
- `/api/ready`
- `/api/copilot/health`
- `/api/metrics`

Partial failure is supported: one unavailable subsystem does not prevent the remaining health indicators from rendering.

### 6.5 Frontend security and UX details

- Dynamic strings are passed through `escapeHtml()` before rendering
- Nginx adds `X-Content-Type-Options`, `Referrer-Policy`, and `X-Frame-Options`
- `server_tokens off` suppresses Nginx version disclosure
- Nginx caches static CSS/JS for one hour
- Buttons are disabled and replaced with loading labels while requests run
- API/network errors include request IDs where available
- Static assets use hashed route-independent URLs? No: the current SPA has no build-time asset hashing. Cache behavior is controlled by Nginx's one-hour static cache policy.

## 7. Backend low-level design

### 7.1 Modules

| Module | Responsibility |
|---|---|
| `api.py` | FastAPI models, middleware, routes, lazy artifact loading, HTTP/Kafka integration |
| `recommender.py` | Online serving facade |
| `model.py` | Artifact-backed two-tower embedding model |
| `ann.py` | NumPy exact retrieval and FAISS index adapter |
| `cold_start.py` | New-user and new-item strategies |
| `data.py` / `preprocessing.py` | MIND parsing and processed representations |
| `train.py` / `model.py` | Offline two-tower implementation |
| `evaluation.py` / `metrics.py` | Ranking/evaluation and ANN benchmark metrics |
| `copilot.py` | Copilot fallback and optional RAG orchestration entry point |
| `agent_graph.py` | LangGraph evidence/retrieve/generate workflow |
| `rag.py` / `vectorstore.py` | RAG ingestion and Qdrant adapter |
| `llm.py` | Ollama HTTP client |
| `streaming.py` | Privacy-safe Kafka event producer/consumer |
| `tracking.py` | MLflow integration |
| `monitoring.py` / `observability.py` | Prometheus and application instrumentation |
| `logging_config.py` | JSON logs and request-ID context |
| `config.py` | Environment configuration |

### 7.2 Application startup

FastAPI is created in `src/personalizerecommender/api.py`. It does not load the recommender during application startup. The `_recommender` singleton is initialized lazily through `get_recommender()`:

```text
First artifact-backed request
  -> acquire process lock
  -> construct Recommender
  -> load mappings and embeddings
  -> load news catalog
  -> select HNSW, flat FAISS, or NumPy
  -> initialize popularity/cold-start components
  -> set APP_READY=1
  -> unlock
```

Subsequent concurrent requests use the initialized singleton.

The startup advantage is fast liveness: `/health` does not read model files. The tradeoff is that an initial recommendation or `/ready` call may incur a cold startup cost. A production deployment should use readiness probes and prewarming if a fixed startup latency is required.

The lifespan hook closes cached Qdrant/Ollama resources and flushes the Kafka producer during shutdown.

### 7.3 Backend settings

`Settings` reads environment variables at process import time.

| Setting | Default | Purpose |
|---|---|---|
| `PERSONALIZERECOMMENDER_ARTIFACTS` or `ARTIFACTS` | `artifacts` | Artifact root |
| `PERSONALIZERECOMMENDER_DATA_DIR` or `DATA_DIR` | repository layout fallback | Processed data |
| `PERSONALIZERECOMMENDER_MODELS_DIR` or `MODELS_DIR` | repository layout fallback | Saved model artifacts |
| `MODEL_VERSION` | `dev` | Version label in health and metrics |
| `LLM_PROVIDER` | `fallback` | Provider hint |
| `RAG_ENABLED` | `false` | Enable LangGraph/Qdrant/Ollama path |
| `RAG_TOP_K` | `5` | Copilot retrieval count |
| `RAG_EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | RAG and fallback vector model |
| `QDRANT_URL` / collection / key | local defaults | Vector store location |
| `OLLAMA_BASE_URL` / model / timeout | local defaults | Generation service |
| `KAFKA_BOOTSTRAP_SERVERS` | `localhost:9092` | Kafka broker |
| `KAFKA_EVENTS_ENABLED` | false in streaming module | Enable Kafka publishing |
| `EVENT_USER_HASH_SALT` | required for event pseudonymization | HMAC secret |

The Compose stack supplies container URLs such as `http://qdrant:6333` and `http://ollama:11434`.

### 7.4 Pydantic API contracts

| Model | Fields | Validation |
|---|---|---|
| `CopilotRequest` | `user_id`, `question` | 1-128 characters; 1-2000 characters |
| `NewUserRequest` | `k`, `exclude` | k 1-100; exclude up to 500 values |
| `NewArticleRequest` | `title`, `category`, `k` | title 1-1000 and non-whitespace; category 0-100; k 1-100 |
| `InteractionEventRequest` | `user_id`, `news_id`, `event_type`, `occurred_at` | IDs 1-128; allowed event types only |

The Pydantic title validator rejects whitespace-only titles.

## 8. HTTP API low-level design

### 8.1 Request middleware

For every HTTP request:

1. Resolve or generate `X-Request-ID`
2. Attach it to request state
3. Add it to Python context-variable logging state
4. Start an in-process monotonic timer
5. Call downstream
6. Normalize the route to a Starlette route template
7. Increment Prometheus counters and observe latency
8. Emit an INFO/WARN/ERROR JSON log
9. Reset request-ID context
10. Return `X-Request-ID`

Caller-supplied IDs are accepted only when they match:

```text
[A-Za-z0-9._:-]{1,128}
```

Unexpected exceptions become a sanitized HTTP 500 payload containing only `detail` and `request_id`; exception details are not returned to clients.

### 8.2 Endpoint contracts

| Method | Path | Main behavior | Main error behavior |
|---|---|---|---|
| GET | `/health` | Liveness and model-version label | Always artifact-independent |
| GET | `/ready` | Load and validate core recommender | 503 if artifact loading fails |
| GET | `/recommendations/{user_id}` | Warm or cold-start recommendations | 404 for no candidates; 422/503 for domain/dependency failures |
| GET | `/users/{user_id}/profile` | Known history or unknown-user marker | 404/422/503 through shared error translation |
| POST | `/recommendations/cold-start/new-user` | Popularity and exploration | 422/503 |
| POST | `/recommendations/cold-start/new-article` | Content plus popularity hybrid | 422/503 |
| GET | `/recommendations/similar/{news_id}` | Existing-item semantic neighbors | 404 unknown item |
| POST | `/events/interactions` | Confirm Kafka interaction ingestion | 202 accepted; 503 if Kafka unavailable |
| POST | `/copilot` | Evidence-grounded explanation | Copilot has deterministic fallbacks |
| GET | `/copilot/health` | RAG and Ollama dependency status | Optional and non-blocking |
| GET | `/metrics` | Prometheus text exposition | 200 by default |

FastAPI-generated OpenAPI documentation is available at `/docs`; Nginx also exposes `/openapi.json`.

### 8.3 Shared error translation

The `_safe_call()` helper translates domain exceptions:

| Exception | HTTP result |
|---|---|
| `KeyError` | 404 |
| `Pydantic/request validation` | 422 |
| `ValueError` | 422 |
| `FileNotFoundError`, `RuntimeError` | 503 |

Unexpected exceptions reach middleware and become HTTP 500.

## 9. Offline data and training design

### 9.1 Data inputs

The primary benchmark is Microsoft MIND-small. The repository expects train/dev behaviors and news TSV files. Processed runtime files include, depending on notebook output:

```text
data/processed/
  news.parquet
  train_history.parquet
  train_interactions.parquet
  validation_interactions.parquet
  test_interactions.parquet
  user_to_idx.json
  item_to_idx.json
```

Notebooks 01-06 build the reusable offline and runtime artifacts. A tiny MIND-shaped fixture supports deterministic CI and smoke tests.

### 9.2 Temporal evaluation

The repository intentionally separates historical training interactions from future validation/test interactions. This prevents an item or impression from the future leaking into the training data and gives a more realistic evaluation scenario.

Recommended interviewer explanation:

> We train on past interactions, evaluate on later interactions, and use saved embeddings for serving. This avoids the optimistic leakage of randomly shuffling user-history data.

### 9.3 Two-tower model

`TwoTowerArtifactModel` is an inference-only representation of saved Notebook 04 artifacts:

- `user_embeddings.npy`
- `item_embeddings.npy`
- `user_to_idx.json`
- `item_to_idx.json`
- optional `two_tower_metadata.json`

Validation checks:

- embeddings are two-dimensional
- row counts match mapping sizes
- dimensions match
- no NaN or infinite values

The model does not store PyTorch parameters or execute neural-network inference at serving time. It loads matrices and performs vector lookup plus dot-product/cosine retrieval.

### 9.4 Offline evaluation

The system is designed to report metrics such as:

- AUC
- MRR
- NDCG@5 and NDCG@10
- Recall@5 and Recall@10
- catalog coverage
- ANN recall versus exact retrieval

Thresholds in `README.md` are example promotion gates, not reported benchmark results:

```text
Recall@10 >= 0.20
NDCG@10 >= 0.15
MRR       >= 0.15
AUC       >= 0.55
```

For an interview, explain that promotion thresholds should be calibrated against the actual dataset, baseline, business cost, and online experiment.

## 10. Online personalized retrieval design

### 10.1 Artifact loading

`Recommender.__init__()` loads:

1. A `TwoTowerArtifactModel`
2. `news.parquet`
3. The training interaction table
4. A cold-start recommender
5. A content or personalized ANN retrieval index
6. A news metadata lookup

The item-to-index mapping is converted to a stable news-ID array. This array is used as the FAISS and brute-force identity side table.

### 10.2 Warm-user flow

```text
GET /recommendations/{user_id}?k=N
  -> validate k and exclusions
  -> lookup user_id in user_to_idx
  -> retrieve precomputed user vector
  -> search item embeddings/index for search_k
  -> exclude requested IDs
  -> attach news metadata
  -> add rank and recommendation_reason="two_tower"
  -> publish best-effort recommendation event
```

`search_k` includes requested exclusions so excluded items do not reduce the final result count. The API limits k to 100.

Cosine search is used for exact retrieval:

```text
normalize item_vectors
normalize query
scores = item_vectors @ query
argpartition top k
stable sort
```

The retrieval mode is determined by artifact availability:

1. `items_hnsw_ip.faiss`
2. `items_flat_ip.faiss`
3. Exact NumPy brute force

If a saved FAISS index cannot be loaded, serving falls back to exact NumPy.

### 10.3 Warm/cold decision

The mode is classified from the user mapping:

- If `user_id` exists in `user_to_idx`: `two_tower`
- Otherwise: `cold_start_popularity_exploration`

A warm user can still become effectively cold if its precomputed embedding is stale or missing. Unknown users are routed without an error.

### 10.4 Profile response

`/users/{user_id}/profile` returns:

```json
{
  "user_id": "u1",
  "known_user": true,
  "history_count": 12,
  "history": ["n1", "n2"],
  "retrieval_mode": "faiss_hnsw"
}
```

Unknown-user behavior is:

```json
{
  "user_id": "u1",
  "known_user": false,
  "history": []
}
```

Profile history is read from `train_history.parquet`, limited to the final 50 article IDs. It is a development/repository artifact, not a privacy-safe production profile store.

## 11. Cold-start design

### 11.1 New users

The new-user algorithm is deterministic:

1. Count training clicks per catalog item
2. Normalize popularity to `[0, 1]`
3. Reserve approximately 20% of slots for exploration
4. Fill the remaining slots with the highest-popularity items
5. Randomly sample exploration items using seed 42
6. Merge, deduplicate, truncate to k, and add ranks

The code forces at least one popular item when k is greater than one. Excluded IDs are removed first.

Reasons:

- `popular_content`
- `exploration`

Tradeoffs:

- Easy to explain and reproducible
- No personalized user signal
- Popularity is biased toward high-frequency catalog items
- The fixed 20% exploration ratio may be inappropriate for all contexts

### 11.2 New articles

New-article retrieval uses:

```text
title/category
  -> all-MiniLM-L6-v2 embedding
  -> L2-normalized query
  -> saved article_content.faiss
  -> k nearest existing articles
  -> retrieve catalog popularity
  -> 80% content similarity + 20% popularity
  -> stable sort
```

The runtime loads SentenceTransformer and FAISS lazily to keep warm-user serving and CI lightweight.

Saved resources:

```text
models/cold_start/article_content_embeddings.npy
models/cold_start/article_content.faiss
```

They must contain one embedding for each news row in the same catalog order.

The existing-item path is a wrapper around new-article retrieval:

1. Verify the catalog news ID
2. Retrieve title/category
3. Perform content retrieval
4. Remove the source item

## 12. Kafka event design

### 12.1 Topics

| Topic | Producer | Purpose |
|---|---|---|
| `user-interactions` | Frontend/API | Click, save, share, dismiss, and impression events |
| `recommendation-events` | API recommendation and cold-start endpoints | Serving analytics |
| `dead-letter-events` | Reserved in stream constants and Compose initialization | Future consumer failure handling |

Compose initializes all three topics with three partitions and replication factor one.

### 12.2 Event envelope

Kafka events use versioned JSON:

```json
{
  "schema_version": 1,
  "event_id": "uuid",
  "event_type": "user_click",
  "occurred_at": "ISO-8601 UTC",
  "request_id": "request-id",
  "user_key": "HMAC-SHA-256",
  "payload": {
    "news_id": "n1",
    "event_type": "click"
  }
}
```

Raw user IDs and request bodies are not serialized. The user ID is transformed with HMAC-SHA-256 using `EVENT_USER_HASH_SALT`.

### 12.3 Producer settings

- `acks=all`
- Idempotence enabled
- retries: 5
- linger: 5 ms
- key: pseudonymous `user_key`
- asynchronous recommendation events
- synchronous user interaction events

Recommendation events do not block or fail a recommendation response if Kafka delivery is unavailable. That is a clear availability tradeoff: analytics events can be dropped or delay until delivery; core recommendations remain available.

The `/events/interactions` endpoint uses `wait_for_delivery=True` with a five-second timeout and therefore fails with HTTP 503 if the producer cannot confirm delivery.

### 12.4 Consumer behavior

The Kafka consumer:

- Disables auto-commit
- Uses earliest offset reset
- Parses JSON
- Processes or writes to JSONL
- Flushes the file
- Manually commits each record
- Exposes consumed-event metrics

The current sink is local JSONL storage. This is suitable for demos and RAG ingestion; production requires partitioned object storage, warehouse loading, a replay strategy, and dead-letter handling.

## 13. RAG and copilot low-level design

### 13.1 Evidence sources

The copilot may retrieve:

- Known-user profile from processed history
- Up to five recommendations
- Policy/news documents in Qdrant
- Privacy-safe aggregate event summaries
- Built-in deterministic policy snippets

The LLM is never given direct database or filesystem tools. It receives text evidence and is asked to generate an explanation.

### 13.2 LangGraph flow

```text
START
  -> recommendation_evidence
       profile
       recommendations
  -> retrieve_knowledge
       Qdrant cosine search
       source metadata
  -> generate_answer
       Ollama
       or deterministic fallback
  -> END
```

The graph state contains:

- `user_id`
- `question`
- `profile`
- `recommendations`
- `retrieved_documents`
- `retrieval_error`
- `answer`
- `provider`
- `sources`

The raw user ID is used internally to retrieve evidence but is not sent as the user's direct identity to the RAG document store.

### 13.3 Provider behavior

#### RAG enabled

1. Build or reuse a graph keyed by recommender identity and service settings
2. Retrieve profile/recommendations
3. Search Qdrant
4. Try Ollama generation
5. Fall back to deterministic text if Ollama fails
6. Return evidence and source metadata

#### RAG disabled

The API may use:

- Ollama-only grounded generation
- Built-in policy matching
- Deterministic recommendation-title fallback

#### Fallback answer

The deterministic fallback:

- Lists up to three returned article titles or IDs
- States that it uses only returned evidence
- Adds source IDs when knowledge documents are available
- Explicitly says no extra personal attributes are inferred

### 13.4 RAG ingestion

The ingestion script creates embeddings for policy markdown, article metadata, and JSONL event summaries. `QdrantVectorStore`:

1. Loads `all-MiniLM-L6-v2`
2. Generates normalized vectors
3. Ensures the collection exists
4. Rejects dimension drift
5. Uses deterministic UUID5 point IDs based on collection, source ID, and chunk index
6. Upserts points in batches
7. Includes text and metadata in the payload

The collection uses cosine distance.

Upsert retries use 0.5-second and 1-second delays for `ResponseHandlingException`.

Search:

1. Validate non-empty query and limit
2. Confirm collection exists
3. Embed and normalize query
4. Query top-k points
5. Return text, score, source ID, source type, and title

## 14. MLOps design

### 14.1 MLflow

MLflow has:

- PostgreSQL as its metadata backend
- A dedicated artifact volume
- A loopback-bound HTTP service
- Optional use by experiment scripts and Airflow

MLflow is not in the core recommendation serving request path. Training/evaluation scripts can log metrics and artifacts without making serving depend on MLflow availability.

### 14.2 Airflow DAG

`personalizerecommender_daily_artifact_quality` runs daily at 02:00, with catchup disabled and one active run.

Task flow:

```text
validate_saved_artifacts
  +-> summarize_processed_data
  +-> evaluate_baselines
  +-> inspect_two_tower_model
  +-> validate_two_tower_artifacts
              |
              v
       evaluate_two_tower
              |
              +-> benchmark_ann_retrieval
              |
              v
       consolidate_metric_reports
```

Tasks run existing CLI scripts and write run-specific reports under `artifacts/airflow/<logical-date>/`.

The DAG does not retrain or overwrite canonical notebook artifacts.

Default Airflow retries are two times with five-minute delays. Selected tasks have 20-90 minute execution timeouts.

### 14.3 Promotion pattern

The repository's production promotion pattern should be:

```text
Train candidate
  -> evaluate offline with temporal data
  -> compare against baseline
  -> run evaluation gates
  -> log to MLflow
  -> write versioned artifacts
  -> run artifact validation
  -> canary deploy
  -> online A/B test
  -> promote or rollback
```

The current repository demonstrates the offline/artifact/evaluation portions. A production control plane would require signed artifacts, artifact registry, migration checks, and a rollback pointer.

## 15. Observability design

### 15.1 Structured logs

API logs are one-line JSON records emitted to stdout.

Common fields include:

- `request_id`
- HTTP method
- normalized route
- status code
- duration milliseconds
- event name
- error type
- no raw request body
- no raw user ID in access logging

Kafka and RAG events additionally log topic, error, collection, or attempt metadata.

Docker Compose can inspect logs with:

```powershell
docker compose logs -f api
```

### 15.2 Prometheus metrics

HTTP and application metrics:

| Metric | Type | Purpose |
|---|---|---|
| `personalizerecommender_requests_total` | Counter | Request count by route, method, status |
| `personalizerecommender_request_latency_seconds` | Histogram | End-to-end request latency |
| `personalizerecommender_errors_total` | Counter | HTTP 4xx/5xx errors |
| `personalizerecommender_recommendation_requests_total` | Counter | Recommendation endpoint volume |
| `personalizerecommender_recommendation_latency_seconds` | Histogram | Recommendation latency |
| `personalizerecommender_app_up` | Gauge | API process up |
| `personalizerecommender_app_ready` | Gauge | Core artifacts ready |
| `personalizerecommender_app_info` | Gauge | Static model-version metadata |

Copilot/RAG metrics:

| Metric | Purpose |
|---|---|
| `personalizerecommender_copilot_total` | Copilot calls by provider |
| `personalizerecommender_llm_fallback_total` | Deterministic fallback count |
| `personalizerecommender_rag_retrieval_total` | RAG success/error count |
| `personalizerecommender_rag_retrieval_latency_seconds` | RAG latency |
| `personalizerecommender_rag_documents_ingested_total` | Indexed document count |
| `personalizerecommender_ollama_requests_total` | Ollama request outcome |
| `personalizerecommender_ollama_request_latency_seconds` | Ollama latency |

Streaming metrics:

| Metric | Purpose |
|---|---|
| `personalizerecommender_kafka_events_published_total` | Successfully delivered events |
| `personalizerecommender_kafka_events_failed_total` | Delivery failures |
| `personalizerecommender_kafka_events_consumed_total` | Consumed events |

Route labels are templates, never raw user or news identifiers.

### 15.3 Grafana

Grafana is provisioned with:

- Prometheus as the default datasource
- A PersonalizeRecommender dashboard
- Anonymous auth disabled
- Signup disabled
- A required local administrator password in Compose

Prometheus retains 15 days of metrics by default.

## 16. Docker and deployment design

### 16.1 API container

The API container:

- Runs a read-only root filesystem
- Uses `/tmp` as a 256 MB no-exec, no-setuid, no-setgid tmpfs
- Drops all Linux capabilities
- Enables `no-new-privileges`
- Mounts data, models, and artifacts read-only
- Mounts a Hugging Face cache volume
- Performs `/ready` health checks
- Uses a 180-second initial start period

The container is intended for CPU/local operation. Thread controls limit OpenMP and MKL worker counts.

### 16.2 Web container

The frontend is built independently and served by Nginx:

```text
Browser -> Nginx :8080
          -> static SPA
          -> /api/* to api:8000
```

Nginx is the same-origin boundary, preventing browser CORS configuration in normal Compose usage.

### 16.3 Environment file

Local secret-bearing values include:

- Grafana admin password
- MLflow database password
- Event HMAC salt
- Kafka cluster ID in a demo environment
- Airflow database password
- Airflow API secret key
- Optional Airflow Fernet key
- Optional Qdrant API key

`.env.example` is a safe template. Real `.env` must be ignored and never committed.

### 16.4 Health checks

| Target | Endpoint/check | Purpose |
|---|---|---|
| API | `GET /ready` | Artifact-backed readiness |
| Frontend | `GET /healthz` | Nginx availability |
| Prometheus | `/-/healthy` | Monitoring availability |
| Grafana | `/api/health` | Grafana availability |
| MLflow | `/health` | Tracking availability |
| Kafka | broker API versions | Broker availability |
| Ollama | `ollama list` | Service availability |
| Airflow | API v2 health | Scheduler/API availability |

`/health` is liveness only and intentionally does not load artifacts.

## 17. CI/CD design

### 17.1 CI

Pull requests and pushes to `main` run the CI workflow.

Quality job:

1. Test Python 3.11 and 3.12
2. Install development, recommendation, LLM, streaming, and tracking dependencies
3. Set up Node.js 22
4. Run frontend Node tests
5. Syntax-check frontend JavaScript and Python dev server
6. Run Ruff
7. Run MyPy
8. Run Pytest with coverage
9. Run `pip-audit`

Container job:

1. Prepare `.env` from `.env.example`
2. Validate base and orchestration Compose configuration
3. Build web, API, MLflow, and Airflow images
4. Parse the Airflow DAG in the Airflow container

### 17.2 CD

Tag pushes matching `v*` or manual workflow dispatch:

1. Re-run reusable CI
2. Authenticate to GHCR
3. Generate tag and SHA image metadata
4. Build with Buildx
5. Push web, API, Airflow, and MLflow images
6. Attach provenance and SBOM

### 17.3 GitHub deployment conventions

The code workflow is:

```text
feature/* -> pull request -> CI -> review -> main -> v-tag -> GHCR images
```

The repository does not currently include a Kubernetes manifest or managed cloud deployment. Docker Compose is the demonstrated deployment unit.

## 18. Testing strategy

### 18.1 Backend tests

The test suite covers modules including:

- Data validation and parsing
- Preprocessing and interactions
- Baselines and two-tower model shape
- Metrics and temporal evaluation
- ANN retrieval
- Cold start
- FastAPI contracts
- Recommender behavior
- Kafka event creation and publishing
- RAG/vector adapters
- Copilot fallback behavior
- CLI entry points
- Docker stack operations

CLI tests check `--help` and execute core flows with isolated fixtures or stubs.

### 18.2 Frontend tests

Frontend tests test the API client with mocked `fetch` calls:

- `/api/health`
- `/api/recommendations/{id}`
- `/api/users/{id}/profile`
- cold-start endpoints
- similar-item endpoint
- interaction ingestion
- copilot
- error handling
- request IDs

Node syntax checks cover every `frontend/js/*.js` file.

### 18.3 Recommended pre-release checks

```powershell
PYTHONPATH=src pytest -q
ruff check src scripts pipelines tests
mypy src/personalizerecommender
npm test --prefix frontend
docker compose config --quiet
docker compose up --build -d
python scripts/ops/smoke_test_stack.py --data-dir data
```

Use real MIND-small data for benchmark claims, not fixture metrics.

## 19. Sequence diagrams

### 19.1 Personalized request

```text
Browser              Nginx             FastAPI           Recommender         ANN
  |                    |                  |                    |              |
  | GET /api/...       |                  |                    |              |
  |------------------->|                  |                    |              |
  |                    | proxy /...       |                    |              |
  |                    |----------------->|                    |              |
  |                    |                  | get_recommender()  |              |
  |                    |                  |------------------->|              |
  |                    |                  | lazy load artifacts|              |
  |                    |                  |<-------------------|              |
  |                    |                  | recommender.recommend             |
  |                    |                  |------------------->|              |
  |                    |                  |                    | search       |
  |                    |                  |                    |------------->|
  |                    |                  |                    |<-------------|
  |                    |                  | JSON recommendations|              |
  |                    |                  |<-------------------|              |
  |                    | X-Request-ID     |                    |              |
  |<-------------------|------------------|                    |              |
```

### 19.2 Cold-start new article

```text
Browser -> FastAPI -> Recommender -> ColdStartRecommender
                                    -> SentenceTransformer
                                    -> saved FAISS content index
                                    -> news/popularity data
Browser <- ranked article metadata
```

### 19.3 Interaction ingestion

```text
Browser -> FastAPI
            -> Pydantic validation
            -> HMAC user pseudonymization
            -> Kafka producer
            -> broker flush/ack
FastAPI <- event_id/topic
Browser <- HTTP 202

Kafka -> worker consumer -> JSONL sink
```

### 19.4 Copilot

```text
Browser
  -> POST /copilot
  -> LangGraph recommendation_evidence node
       -> profile
       -> recommendations
  -> Qdrant retrieval node
       -> sentence embeddings
       -> cosine search
  -> Ollama generation node
       -> grounded answer
  <- answer/evidence/source/provider
```

## 20. Data structures and artifact contracts

### 20.1 Recommendation result

```json
{
  "user_id": "u1",
  "mode": "two_tower",
  "count": 10,
  "recommendations": [
    {
      "news_id": "n1",
      "rank": 1,
      "score": 0.82,
      "recommendation_reason": "two_tower",
      "title": "Article title",
      "category": "technology",
      "subcategory": "technologyai",
      "abstract": "Article abstract",
      "url": "https://..."
    }
  ]
}
```

Cold-start results differ in `mode`, `recommendation_reason`, and scoring fields.

### 20.2 Kafka event payload

Recommendation payloads include the serving mode, count, and list of news IDs. Interaction payloads include news ID and event type. Neither includes raw request bodies or the raw user ID.

### 20.3 Embedding contract

User and item embeddings must:

- be float matrices
- be finite
- have matching latent dimensions
- match ID mapping lengths
- use rows in the same order as the mappings

FAISS IDs must match item mapping order.

## 21. Security and privacy design

### 21.1 Implemented controls

- Environment-based secrets
- Loopback-bound default ports
- `.env` ignored in Git
- Nginx security headers
- Request-ID validation
- Sanitized unexpected-error response
- HMAC-SHA-256 pseudonymous Kafka user keys
- Raw user IDs omitted from Kafka event bodies
- Read-only data/model/artifact mounts
- Read-only API root filesystem
- All container capabilities dropped
- `no-new-privileges`
- Grafana signup disabled
- Stable low-cardinality Prometheus labels

### 21.2 Remaining production gaps

- No user authentication or role-based authorization
- No per-user or per-IP API rate limiting
- No TLS termination
- No secret vault integration
- No database-level profile privacy controls
- No HMAC key rotation procedure
- No PII classification and retention policy
- No authorization between internal services
- No Kafka SASL/TLS or ACLs
- No Qdrant authentication in the default local setup
- No Ollama network isolation beyond Docker Compose
- No artifact signatures or provenance verification

For public deployment, TLS, authentication, authorization, secret management, network policies, and data retention should be added.

## 22. Scalability and performance

### 22.1 Current model

The current solution loads embedding matrices and FAISS/NumPy indexes in each API process. In a local Docker stack, this is simple and low-latency, but memory and startup scale with catalog size and number of API replicas.

For a larger catalog:

- Store item vectors in an ANN service
- Precompute and cache user vectors
- Keep replicas stateless and immutable
- Use autoscaling based on CPU and recommendation latency
- Add item/catalog caches
- Use batching for LLM or embedding calls
- Partition Kafka topics by pseudonymous user key
- Move profile/history data to a low-latency key-value store
- Separate training, batch ranking, and online retrieval clusters

### 22.2 Bottlenecks

| Component | Potential bottleneck | Mitigation |
|---|---|---|
| NumPy exact retrieval | Catalog matrix scan | Use HNSW/flat FAISS |
| FAISS HNSW | Recall/latency tuning | Tune `efSearch`, index type, and k |
| SentenceTransformer | Model memory and cold load | Lazy load and cache embeddings |
| Ollama | CPU/GPU latency | Timeouts, fallback, batching, model selection |
| Qdrant | Network/embedding latency | Cache vectors and retrieval results |
| Kafka | Producer queue/backpressure | Tune delivery, retries, and partitions |
| Profile parquet | Random file reads | Profile/feature store |
| API singleton | Cross-process artifact duplication | Shared model cache or image-native artifacts |

### 22.3 Consistency

The core serving path is eventual-model consistency with the offline pipeline:

- New model artifacts replace or accompany old ones
- API replicas may observe different artifact versions during a rolling deployment
- Kafka event processing is asynchronous for recommendations
- Interaction ingestion has stronger acknowledgment for explicit API events

Production deployments need a model manifest and atomic pointer to make all replicas serve the same version.

## 23. Failure modes and recovery

| Failure | Detection | Behavior |
|---|---|---|
| Missing data/model files | `/ready`, artifact load exception | HTTP 503, APP_READY=0 |
| Unknown user | User mapping lookup | Popularity/exploration fallback |
| FAISS load failure | Runtime exception | Exact NumPy fallback |
| Missing cold-start index | Request exception | HTTP 503 |
| Kafka unavailable | Publish exception | Recommendation events do not fail recommendations |
| Interaction acknowledgment unavailable | Delivery timeout/error | HTTP 503 |
| Qdrant unavailable | Copilot health/search exception | Fallback answer |
| Ollama unavailable | Ollama timeout/request exception | Deterministic fallback |
| Dimension drift | Qdrant ingestion validation | Raise and stop ingestion |
| Unexpected API exception | Middleware | HTTP 500, request ID |
| Prometheus unavailable | Scrape failure | API remains available |
| MLflow unavailable | Tracking call failure | Core serving remains available |

Core recommendation availability is intentionally decoupled from optional services.

## 24. Operational runbook

### 24.1 Local startup

```powershell
Copy-Item .env.example .env
# Set real Grafana, MLflow, HMAC, and Airflow secrets
docker compose config --quiet
docker compose up --build -d
```

### 24.2 Core verification

```powershell
curl http://127.0.0.1:8000/health
curl http://127.0.0.1:8000/ready
curl "http://127.0.0.1:8000/recommendations/u1?k=10"
curl http://127.0.0.1:8000/metrics
```

Open:

- Frontend: `http://127.0.0.1:5173`
- API: `http://127.0.0.1:8000/docs`
- Prometheus: `http://127.0.0.1:9090`
- Grafana: `http://127.0.0.1:3000`
- MLflow: `http://127.0.0.1:5000`

### 24.3 Workers and RAG

```powershell
docker compose --profile workers up -d
docker compose --profile bootstrap up ollama-model-pull
docker compose --profile tools run --rm rag-ingest
```

### 24.4 Airflow

```powershell
docker compose --profile orchestration up -d
```

The Airflow API is bound on port 8080 by default.

## 25. Interview questions and strong answers

### 25.1 Why a two-tower model?

A two-tower model independently learns user and item embeddings. This allows item embeddings to be precomputed and indexed while each online request performs only a user lookup and vector search. It is a good balance of personalization and retrieval latency.

### 25.2 How do you prevent leakage?

The evaluation design uses earlier interactions for training/history and later interactions for validation/testing. The model is not trained on the future evaluation impressions.

### 25.3 How do you handle cold start?

Unknown users receive deterministic popularity plus exploration. New articles are embedded from title/category and retrieved against a saved content FAISS index, with popularity blended into the result score.

### 25.4 Why separate offline and online systems?

Offline systems perform expensive data preparation and model training. Online systems load precomputed embeddings and serve low-latency queries. This separation keeps inference fast and avoids retraining on each request.

### 25.5 Why FAISS plus NumPy fallback?

FAISS provides approximate retrieval for lower latency; NumPy provides exact retrieval if FAISS is unavailable or the saved index fails. ANN recall should be benchmarked against exact search.

### 25.6 How does the copilot avoid hallucination?

It first retrieves the user's profile, candidate recommendations, and RAG documents. The LLM receives evidence as context and falls back to a deterministic explanation if retrieval or generation fails. It has no arbitrary database or shell tools.

### 25.7 How does Kafka improve the system?

Kafka decouples interaction ingestion from core serving. Producers emit privacy-safe events, and consumers sink or process them asynchronously. Kafka does not delay successful recommendation responses for recommendation analytics.

### 25.8 How do you monitor it?

Prometheus scrapes `/metrics`, Grafana visualizes the metrics, structured JSON logs provide request correlation, and `/health`, `/ready`, and `/copilot/health` expose system state.

### 25.9 What would you improve first for production?

- Add authentication and authorization
- Add a real feature/profile store
- Add atomic model manifests and artifact signatures
- Add online A/B experimentation
- Move Kafka profiles to a streaming feature pipeline
- Add per-user rate limits
- Add distributed tracing
- Add an online learning or incremental profile update service
- Replace parquet profile reads with low-latency storage
- Add explicit data retention and PII controls
- Add blue/green or canary rollout and automatic rollback

### 25.10 What is the tradeoff of the current architecture?

The implementation optimizes for clarity, reproducibility, and local operation. It deliberately uses filesystem artifacts and optional local infrastructure. This is more understandable than a distributed system and appropriate for a portfolio project, but it is not a production replacement for a distributed feature store, model registry, and serving platform.

## 26. Known repository cautions

- The README contains both earlier planned architecture statuses and later implemented stages. The Docker Compose and source code are the best indication of the current implementation.
- Fixture metrics must not be presented as MIND-small benchmark results.
- The local profile store is a parquet file, not a production profile database.
- The copilot's evidence and fallback answer are designed to reduce hallucination but cannot guarantee factual correctness.
- The Airflow DAG validates existing artifacts and is not a retraining DAG.
- The frontend state is in memory and is lost on refresh.
- The event pipeline is a local demo; it lacks a dead-letter processor and warehouse sink.
- HNSW `efSearch`, catalog coverage, popularity weights, and exploration ratios should be measured and tuned by dataset and business objective.

## 27. Quick architecture summary

At a high level:

> The frontend calls FastAPI through Nginx. FastAPI lazily loads saved two-tower embeddings and processed catalog artifacts. Known users receive FAISS or exact NumPy similarity retrieval; unknown users receive popularity plus deterministic exploration; new articles receive SentenceTransformer plus FAISS content retrieval. Optional Kafka captures privacy-safe interactions and serving events. Optional Qdrant and Ollama add an evidence-first RAG copilot. Prometheus and Grafana observe traffic and health, Airflow validates artifacts daily, MLflow tracks experiments, and GitHub Actions builds and publishes containers.
