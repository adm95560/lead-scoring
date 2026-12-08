# Image unique pour l'application (Streamlit) et l'API (FastAPI).
#   docker build -t leadscoring .
#   docker run -p 8501:8501 leadscoring                       → application
#   docker run -p 8000:8000 leadscoring api                   → API (documentation sur /docs)
#   docker run -v $PWD/data:/app/data leadscoring train --config configs/ma_base.yaml
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    LEADSCORING_MODELS_DIR=/app/models
WORKDIR /app

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY leadscoring/ leadscoring/
COPY configs/ configs/
COPY models/ models/
COPY streamlit_app.py docker-entrypoint.sh ./

RUN chmod +x docker-entrypoint.sh && useradd --create-home app && chown -R app /app
USER app

EXPOSE 8501 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s CMD ["python", "-m", "leadscoring.healthcheck"]
ENTRYPOINT ["./docker-entrypoint.sh"]
CMD ["app"]
