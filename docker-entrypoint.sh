#!/bin/sh
# app (défaut) : application Streamlit · api : API FastAPI · autre : commande leadscoring (train, score...)
set -e
case "$1" in
  app) exec streamlit run streamlit_app.py --server.port="${PORT:-8501}" --server.address=0.0.0.0 \
            --server.headless=true --browser.gatherUsageStats=false ;;
  api) exec uvicorn leadscoring.api:app --host 0.0.0.0 --port "${PORT:-8000}" --workers "${WORKERS:-2}" ;;
  *)   exec python -m leadscoring "$@" ;;
esac
