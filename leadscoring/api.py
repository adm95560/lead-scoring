"""API REST pour brancher le score dans un CRM ou un outil interne.

Lancer : uvicorn leadscoring.api:app --port 8000   (documentation interactive sur /docs)

Variables d'environnement :
  LEADSCORING_MODELS_DIR   dossier des modèles entraînés (défaut : models/)
  LEADSCORING_API_KEY      si définie, chaque appel doit envoyer l'en-tête X-API-Key
"""
from __future__ import annotations

import json
import math
import os
import secrets
from functools import lru_cache
from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.responses import Response
from pydantic import BaseModel, Field

from . import __version__
from .config import ROOT
from .data import read_bytes
from .scoring import LeadScorer

MODELS_DIR = Path(os.environ.get("LEADSCORING_MODELS_DIR", ROOT / "models"))
MAX_ROWS = int(os.environ.get("LEADSCORING_MAX_ROWS", "100000"))

app = FastAPI(
    title="Lead Scoring API",
    version=__version__,
    description="Score et explication de prospects, pour n'importe quelle base entraînée avec `python -m leadscoring train`.",
)


def check_key(x_api_key: str | None = Header(default=None)) -> None:
    expected = os.environ.get("LEADSCORING_API_KEY")
    if expected and not (x_api_key and secrets.compare_digest(x_api_key, expected)):
        raise HTTPException(status_code=401, detail="Clé d'API absente ou invalide (en-tête X-API-Key)")


def available_models() -> list[str]:
    return sorted(p.parent.name for p in MODELS_DIR.glob("*/model.joblib"))


@lru_cache(maxsize=16)
def get_scorer(name: str) -> LeadScorer:
    if name not in available_models():
        raise HTTPException(status_code=404, detail=f"Modèle inconnu : {name}. Disponibles : {available_models()}")
    return LeadScorer(MODELS_DIR / name)


class ScoreRequest(BaseModel):
    prospects: list[dict[str, Any]] = Field(..., description="Une ligne par prospect, colonnes comme dans la base d'origine")
    mapping: dict[str, str] = Field(default_factory=dict, description="Renommage : {colonne_envoyée: colonne_attendue}")
    allow_missing_columns: bool = False
    explain: bool = True

    model_config = {"json_schema_extra": {"examples": [{
        "prospects": [{"id_prospect": "A1", "age": 35, "job": "student", "marital": "single",
                       "education": "university.degree", "default": "no", "housing": "yes", "loan": "no",
                       "contact": "cellular", "month": "may", "day_of_week": "mon", "pdays": 999,
                       "previous": 0, "poutcome": "nonexistent", "emp.var.rate": -1.8, "cons.price.idx": 92.9,
                       "cons.conf.idx": -46.2, "euribor3m": 1.3, "nr.employed": 5099.1}],
    }]}}


def _clean(records: list[dict]) -> list[dict]:
    return [{k: (None if isinstance(v, float) and math.isnan(v) else v) for k, v in r.items()} for r in records]


def _run(scorer: LeadScorer, df: pd.DataFrame, mapping: dict, allow_missing: bool, explain: bool):
    if len(df) > MAX_ROWS:
        raise HTTPException(status_code=413, detail=f"Trop de lignes ({len(df)}) : maximum {MAX_ROWS} par appel")
    res = scorer.score_frame(df, mapping, allow_missing, explain=explain)
    if not res.ok:
        raise HTTPException(status_code=422, detail={"message": "Fichier refusé", "validation": res.report.to_dict()})
    return res


@app.get("/health", tags=["service"])
def health() -> dict:
    return {"status": "ok", "version": __version__, "modeles": available_models()}


@app.get("/models", tags=["modèles"], dependencies=[Depends(check_key)])
def list_models() -> list[dict]:
    out = []
    for name in available_models():
        m = json.loads((MODELS_DIR / name / "metrics.json").read_text(encoding="utf-8"))
        best = m["modeles"][m["modele_retenu"]]
        out.append({"nom": name, "modele": m["modele_retenu"], "auc_test": best["auc_test"],
                    "signatures_top20": best["signatures_top20"], "validation": m.get("validation"),
                    "score_probabilite": m.get("score_probabilite", False)})
    return out


@app.get("/models/{name}", tags=["modèles"], dependencies=[Depends(check_key)])
def model_info(name: str) -> dict:
    s = get_scorer(name)
    sch = s.schema
    return {
        "nom": name, **s.bundle.meta,
        "colonnes_attendues": [{"nom": c, "type": "categorie" if c in sch.categorical else "nombre",
                                "libelle": sch.label(c), "valeurs_connues": sch.categories.get(c),
                                "alias": sch.aliases.get(c, [])} for c in sch.features],
        "colonne_id": sch.id_column,
        "metriques": {k: v for k, v in s.bundle.metrics.items() if k != "modeles"},
    }


@app.post("/models/{name}/validate", tags=["scoring"], dependencies=[Depends(check_key)])
def validate_rows(name: str, req: ScoreRequest) -> dict:
    _, report = get_scorer(name).check(pd.DataFrame(req.prospects), req.mapping, req.allow_missing_columns)
    return report.to_dict()


@app.post("/models/{name}/score", tags=["scoring"], dependencies=[Depends(check_key)])
def score_rows(name: str, req: ScoreRequest) -> dict:
    """Score une liste de prospects envoyés en JSON. Renvoie la liste triée, du plus prometteur au moins prometteur."""
    if not req.prospects:
        raise HTTPException(status_code=422, detail="La liste de prospects est vide")
    s = get_scorer(name)
    res = _run(s, pd.DataFrame(req.prospects), req.mapping, req.allow_missing_columns, req.explain)
    return {"modele": name, "score_probabilite": s.shows_probability,
            "validation": res.report.to_dict(),
            "resultats": _clean(res.table.drop(columns="_ligne").to_dict("records"))}


@app.post("/models/{name}/score-file", tags=["scoring"], dependencies=[Depends(check_key)])
async def score_file(name: str, file: UploadFile = File(...), format: str = Form("json"),
                     allow_missing_columns: bool = Form(False)):
    """Score un fichier (CSV, Excel, Parquet, JSON). `format=csv` renvoie directement la liste triée en CSV."""
    s = get_scorer(name)
    try:
        df = read_bytes(await file.read(), file.filename or "fichier.csv")
    except Exception as e:  # fichier illisible : on le dit clairement
        raise HTTPException(status_code=400, detail=f"Fichier illisible : {e}") from e
    res = _run(s, df, {}, allow_missing_columns, True)
    table = res.table.drop(columns="_ligne")
    if format == "csv":
        return Response(table.to_csv(index=False, sep=";").encode("utf-8-sig"), media_type="text/csv",
                        headers={"Content-Disposition": f'attachment; filename="{name}_scores.csv"'})
    return {"modele": name, "score_probabilite": s.shows_probability, "validation": res.report.to_dict(),
            "resultats": _clean(table.to_dict("records"))}
