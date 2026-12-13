# Airflow image kept separate from the recommendation API image so scheduler
# dependencies remain constrained by the official Airflow release.
ARG AIRFLOW_VERSION=3.4.0
FROM apache/airflow:${AIRFLOW_VERSION}-python3.11

ARG AIRFLOW_VERSION=3.4.0
ARG PYTHON_VERSION=3.11
ARG AIRFLOW_CONSTRAINT_URL=https://raw.githubusercontent.com/apache/airflow/constraints-3.4.0/constraints-3.11.txt

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/opt/personalizerecommender/src \
    PERSONALIZERECOMMENDER_HOME=/opt/personalizerecommender \
    PERSONALIZERECOMMENDER_DATA_DIR=/opt/personalizerecommender/data/processed \
    PERSONALIZERECOMMENDER_MODELS_DIR=/opt/personalizerecommender/models \
    PERSONALIZERECOMMENDER_ARTIFACTS=/opt/personalizerecommender/artifacts

USER airflow
COPY --chown=airflow:root docker/airflow/requirements-airflow.txt /tmp/requirements-airflow.txt
RUN pip install --no-cache-dir \
      --constraint "${AIRFLOW_CONSTRAINT_URL}" \
      "apache-airflow==${AIRFLOW_VERSION}" \
      "apache-airflow-providers-standard" \
      -r /tmp/requirements-airflow.txt

WORKDIR /opt/personalizerecommender
COPY --chown=airflow:root pyproject.toml README.md ./
COPY --chown=airflow:root src ./src
COPY --chown=airflow:root scripts ./scripts
COPY --chown=airflow:root pipelines/airflow /opt/airflow/dags

# Install only the PersonalizeRecommender package metadata. The minimal operational
# dependencies above are deliberately managed separately from app extras.
RUN pip install --no-deps --no-build-isolation -e /opt/personalizerecommender

ENV AIRFLOW_HOME=/opt/airflow \
    AIRFLOW__CORE__DAGS_FOLDER=/opt/airflow/dags

CMD ["airflow", "version"]