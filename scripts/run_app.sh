#!/usr/bin/env bash
set -e
cd "$(dirname "$0")/.."
export KAZARADAR_ARCHIVE_DIR="/home/ertkus/Documents/runs/kaza-kontrol/archive"
exec venv/bin/streamlit run app/main.py --server.headless true
