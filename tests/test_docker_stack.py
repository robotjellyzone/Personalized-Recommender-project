from __future__ import annotations

import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def test_compose_contains_application_and_integrations():
  compose = yaml.safe_load((ROOT / "docker-compose.yml").read_text(encoding="utf-8"))
  services = compose["services"]
  assert {
      "api",
      "web",
      "prometheus",
      "grafana",
      "mlflow",
      "mlflow-db",
      "kafka",
      "kafka-init",
      "event-data-init",
      "qdrant",
      "ollama",
  } <= set(services)
  assert services["airflow-api-server"]["profiles"] == ["orchestration"]
  assert services["rag-ingest"]["profiles"] == ["tools"]
  assert services["kafka-interactions-consumer"]["profiles"] == ["workers"]

def test_api_mounts_saved_notebook_artifacts_read_only():
  compose = yaml.safe_load((ROOT / "docker-compose.yml").read_text(encoding="utf-8"))
  api = compose["services"]["api"]
  mounts = {
      mount["target"]: mount
      for mount in api["volumes"]
      if isinstance(mount, dict) and mount.get("type") == "bind"
  }
  assert mounts["/app/data"]["source"] == "${DATA_DIR:-./data}"
  assert mounts["/app/models"]["source"] == "${MODELS_DIR:-./models}"
  assert mounts["/app/artifacts"]["source"] == "${ARTIFACTS_DIR:-./artifacts}"
  assert all(mount.get("read_only") is True for mount in mounts.values())
  assert api["environment"]["DATA_DIR"] == "/app/data"
  assert api["environment"]["MODELS_DIR"] == "/app/models"
  assert api["environment"]["ARTIFACTS"] == "/app/artifacts"


def test_api_is_hardened_and_readiness_is_container_healthcheck():
  compose = yaml.safe_load((ROOT / "docker-compose.yml").read_text(encoding="utf-8"))
  api = compose["services"]["api"]
  assert api["read_only"] is True
  assert api["init"] is True
  assert "ALL" in api["cap_drop"]
  assert "no-new-privileges:true" in api["security_opt"]
  assert "/ready" in " ".join(api["healthcheck"]["test"])


def test_prometheus_scrapes_api_container_on_internal_network():
  prometheus = yaml.safe_load((ROOT / "monitoring/prometheus.yml").read_text(encoding="utf-8"))
  api_jobs = [job for job in prometheus["scrape_configs"] if job["job_name"] == "personalizerecommender-api"]
  assert len(api_jobs) == 1
  assert api_jobs[0]["metrics_path"] == "/metrics"
  assert "api:8000" in api_jobs[0]["static_configs"][0]["targets"]


def test_grafana_waits_for_prometheus_and_uses_provisioning():
  compose = yaml.safe_load((ROOT / "docker-compose.yml").read_text(encoding="utf-8"))
  grafana = compose["services"]["grafana"]
  assert grafana["depends_on"]["prometheus"]["condition"] == "service_healthy"
  assert any("provisioning" in str(volume) for volume in grafana["volumes"])
  assert any("dashboards" in str(volume) for volume in grafana["volumes"])
  dashboard_provisioning = yaml.safe_load(
      (ROOT / "monitoring/grafana/provisioning/dashboards/personalizerecommender.yml")
      .read_text(encoding="utf-8")
  )
  assert dashboard_provisioning["apiVersion"] == 1
  assert dashboard_provisioning["providers"]


def test_grafana_dashboard_is_valid_and_has_panels():
  dashboard_path = ROOT / "monitoring/grafana/dashboards/personalizerecommender-overview.json"
  dashboard = json.loads(dashboard_path.read_text(encoding="utf-8"))
  assert dashboard["panels"]
  assert len(dashboard["panels"]) >= 5


def test_dockerfile_installs_recommendation_extra_and_uses_non_root_user():
  dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")
  assert 'python:3.11-slim' in dockerfile
  assert '.[recommendation,streaming,tracking]' in dockerfile
  assert 'USER 10001:10001' in dockerfile
  assert '"personalizerecommender.api:app"' in dockerfile and '"uvicorn"' in dockerfile


def test_kafka_workers_initialize_the_event_volume_and_skip_http_healthchecks():
  compose = yaml.safe_load((ROOT / "docker-compose.yml").read_text(encoding="utf-8"))
  services = compose["services"]
  initializer = services["event-data-init"]
  assert initializer["profiles"] == ["workers"]
  assert initializer["user"] == "0:0"
  for worker in ("kafka-interactions-consumer", "kafka-recommendations-consumer"):
      assert (
          services[worker]["depends_on"]["event-data-init"]["condition"]
          == "service_completed_successfully"
      )
      assert services[worker]["healthcheck"]["disable"] is True


def test_runtime_data_is_excluded_from_image_build_context():
  dockerignore = (ROOT / ".dockerignore").read_text(encoding="utf-8")
  for entry in ("data/", "models/", "artifacts/"):
      assert entry in dockerignore


def test_integrations_are_containerized_and_airflow_is_opt_in():
  compose = yaml.safe_load((ROOT / "docker-compose.yml").read_text(encoding="utf-8"))
  assert "mlflow" in compose["services"]
  assert "kafka" in compose["services"]
  assert compose["services"]["airflow-db"]["profiles"] == ["orchestration"]


def test_api_startup_is_not_blocked_by_optional_kafka():
  compose = yaml.safe_load((ROOT / "docker-compose.yml").read_text(encoding="utf-8"))
  api = compose["services"]["api"]
  # Recommendation serving remains available with Kafka disabled/not installed.
  assert "depends_on" not in api
  assert api["environment"]["KAFKA_EVENTS_ENABLED"] == "${KAFKA_EVENTS_ENABLED:-false}"
  assert api["environment"]["KAFKA_BOOTSTRAP_SERVERS"] == "${KAFKA_BOOTSTRAP_SERVERS_API:-kafka:9092}"