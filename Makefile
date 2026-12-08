.PHONY: install test lint train app api docker web
install:       ## installe les dépendances (développement)
	pip install -r requirements-dev.txt
test:          ## lance les tests
	pytest
lint:
	ruff check .
train:         ## réentraîne les modèles fournis
	python -m leadscoring train --config configs/bank_marketing.yaml
	python -m leadscoring train --config configs/demo_b2b.yaml
web:           ## régénère le site statique docs/ à partir du modèle UCI
	python -m leadscoring export-web --model bank_marketing
	python scripts/plot_gain.py bank_marketing reports/figures/courbe_gain.png
app:
	streamlit run streamlit_app.py
api:
	uvicorn leadscoring.api:app --reload --port 8000
docker:        ## application + API avec Docker
	docker compose up --build
