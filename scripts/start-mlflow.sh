#!/usr/bin/env bash
set -euo pipefail

# Use the SQLite database stored directly under /data for DinoML experiments
BACKEND_STORE_URI="sqlite:////data/Documents/DinoML/github_dev/mlflow.db"

# Configure host and CORS headers for local and LAN access
ALLOWED_HOSTS="triceraptor.club-linux.ch,triceraptor.club-linux.ch:5000,192.168.1.36,192.168.1.36:5000,localhost,localhost:5000,127.0.0.1,127.0.0.1:5000"
CORS_ORIGINS="http://triceraptor.club-linux.ch:5000,http://192.168.1.36:5000,http://localhost:5000,http://127.0.0.1:5000"

exec mlflow ui \
  --backend-store-uri "${BACKEND_STORE_URI}" \
  --host 0.0.0.0 \
  --port 5000 \
  --workers 1 \
  --allowed-hosts "${ALLOWED_HOSTS}" \
  --cors-allowed-origins "${CORS_ORIGINS}"
