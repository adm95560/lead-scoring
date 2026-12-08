import importlib

import pytest
from fastapi.testclient import TestClient

from leadscoring.training import save


@pytest.fixture()
def client(bundle, tmp_path, monkeypatch):
    save(bundle, tmp_path / "test_leads")
    monkeypatch.setenv("LEADSCORING_MODELS_DIR", str(tmp_path))
    monkeypatch.delenv("LEADSCORING_API_KEY", raising=False)
    import leadscoring.api as api
    api = importlib.reload(api)
    return TestClient(api.app)


def test_health_and_models(client):
    assert client.get("/health").json()["modeles"] == ["test_leads"]
    info = client.get("/models/test_leads").json()
    assert {c["nom"] for c in info["colonnes_attendues"]} == {"canal", "taille", "visites", "jours_dernier_contact"}
    assert client.get("/models/inconnu").status_code == 404


def test_score_json(client, leads):
    rows = leads.drop(columns="resultat").head(5).to_dict("records")
    r = client.post("/models/test_leads/score", json={"prospects": rows})
    assert r.status_code == 200
    assert [x["rang"] for x in r.json()["resultats"]] == [1, 2, 3, 4, 5]


def test_invalid_payload_returns_report(client):
    r = client.post("/models/test_leads/score", json={"prospects": [{"canal": "web"}]})
    assert r.status_code == 422
    assert r.json()["detail"]["validation"]["ok"] is False


def test_score_file_csv(client, leads):
    data = leads.drop(columns="resultat").head(20).to_csv(index=False, sep=";").encode()
    r = client.post("/models/test_leads/score-file", files={"file": ("p.csv", data)}, data={"format": "csv"})
    assert r.status_code == 200 and r.text.count("\n") == 21


def test_api_key(client, monkeypatch):
    monkeypatch.setenv("LEADSCORING_API_KEY", "secret")
    assert client.get("/models").status_code == 401
    assert client.get("/models", headers={"X-API-Key": "secret"}).status_code == 200
