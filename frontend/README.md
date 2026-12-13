# PersonalizeRecommender frontend

A responsive, dependency-light browser interface for the existing PersonalizeRecommender FastAPI backend. It uses semantic HTML, CSS, and native ES modules; no Node package installation or frontend build step is required.

## Features

- Personalized discovery using `GET /recommendations/{user_id}`.
- User history/profile drawer using `GET /users/{user_id}/profile`.
- Cold-start audience feed using `POST /recommendations/cold-start/new-user`.
- New-article content discovery using `POST /recommendations/cold-start/new-article`.
- Similar-article search using `GET /recommendations/similar/{news_id}`.
- Interaction events using `POST /events/interactions` (requires Kafka publishing enabled in the backend).
- Grounded AI copilot using `POST /copilot`.
- Service health, readiness, copilot status, and Prometheus exposition views.

## Local development

Start FastAPI in terminal 1 from the repository root:

```bash
pip install -e ".[recommendation,llm,streaming]"
PYTHONPATH=src uvicorn personalizerecommender.api:app --host 127.0.0.1 --port 8000
```

Start the frontend in terminal 2:

```bash
python frontend/dev_server.py --host 127.0.0.1 --port 5173 --api-url http://127.0.0.1:8000
```

Open http://127.0.0.1:5173. The development server proxies `/api/*` to FastAPI, so CORS does not need to be enabled.

## Docker

The `web` service is added to the repository's main Compose stack. It serves static files with an unprivileged Nginx container and proxies `/api/*` to the `api` service on the Docker network:

```bash
docker compose build web
docker compose up -d web api
```

Open http://localhost:5173.

## Tests

```bash
node --test frontend/tests/*.test.mjs
```

The tests cover query construction, request IDs, JSON requests/responses, error translation, and network failure handling.

## API proxy contract

The browser calls `/api` relative to the same origin. Nginx and the local development server strip the `/api` prefix before forwarding to FastAPI. For example, `/api/recommendations/U100?k=8` is forwarded to `/recommendations/U100?k=8`.
