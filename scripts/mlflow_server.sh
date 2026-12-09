#!/usr/bin/env bash
# MLflow tracking server cục bộ (không cần Docker) — cùng cấu hình với dịch vụ "mlflow" trong docker-compose.yml.
#   bash scripts/mlflow_server.sh        → http://localhost:5001
# Cài lần đầu: python -m venv .venv-mlflow && .venv-mlflow/bin/pip install mlflow==3.17.2 pandas
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p mlops/artifacts
exec .venv-mlflow/bin/mlflow server --host 127.0.0.1 --port "${MLFLOW_PORT:-5001}" \
  --backend-store-uri sqlite:///mlops/mlflow.db --artifacts-destination mlops/artifacts
