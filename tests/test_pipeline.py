import json

import numpy as np
import pandas as pd

from leadscoring.cli import main
from leadscoring.scoring import LeadScorer, ModelBundle, priority
from leadscoring.training import save


def test_training_produces_metrics(bundle):
    m = bundle.metrics
    assert m["modele_retenu"] == "XGBoost" and m["split"] == "temporal"
    best = m["modeles"]["XGBoost"]
    assert 0.6 < best["auc_test"] <= 1
    assert "test_aleatoire" in best                       # comparaison au découpage au hasard
    assert len(bundle.reference) == m["nb_test"]


def test_score_frame_ranks_and_explains(bundle, leads):
    scorer = LeadScorer(bundle)
    res = scorer.score_frame(leads.drop(columns="resultat").head(200))
    assert res.ok
    t = res.table
    assert list(t["rang"]) == list(range(1, 201))
    assert t["score_brut"].is_monotonic_decreasing
    assert set(t["priorite"]) <= {"Haute", "Moyenne", "Basse"}
    assert t["id_prospect"].str.startswith("L").all()     # identifiant d'origine conservé
    assert (t["points_forts"].str.len() > 0).any()
    # La somme des contributions + la base redonne le score (propriété de SHAP).
    margin = np.log(t["score_brut"] / (1 - t["score_brut"]))
    contrib = res.contributions.loc[t["_ligne"]].sum(axis=1).values
    assert np.allclose(margin - contrib, (margin - contrib)[0], atol=1e-3)


def test_single_prospect_gets_a_priority(bundle, leads):
    res = LeadScorer(bundle).score_frame(leads.head(1))
    assert res.ok and res.table.loc[0, "priorite"] in {"Haute", "Moyenne", "Basse"}
    assert priority(95) == "Haute" and priority(75) == "Moyenne" and priority(10) == "Basse"


def test_sentinel_is_explained_in_words(bundle, leads):
    scorer = LeadScorer(bundle)
    row = pd.Series({"jours_dernier_contact": -1, "visites": 3})
    assert scorer.describe("jours_dernier_contact", row) == "Jamais contacté"
    assert scorer.describe("visites", row) == "Visites du site : 3"


def test_save_load_and_cli(bundle, leads, tmp_path):
    save(bundle, tmp_path / "m")
    assert ModelBundle.load(tmp_path / "m").metrics == bundle.metrics
    assert json.loads((tmp_path / "m" / "schema.json").read_text())["id_column"] == "ref_lead"
    inp = tmp_path / "prospects.csv"
    leads.drop(columns="resultat").head(50).rename(columns={"canal": "Source"}).to_csv(inp, sep=";", index=False)
    out = tmp_path / "scores.csv"
    assert main(["score", "--model", str(tmp_path / "m"), "--input", str(inp), "--output", str(out)]) == 0
    assert len(pd.read_csv(out, sep=";")) == 50
    bad = tmp_path / "bad.csv"
    leads[["canal"]].to_csv(bad, index=False)
    assert main(["validate", "--model", str(tmp_path / "m"), "--input", str(bad)]) == 1


def test_logistic_regression_is_explained_too(leads, config):
    from dataclasses import replace

    from leadscoring.training import train
    cfg = replace(config, models=["logistic"], deploy_model="auto", calibration="isotonic")
    b = train(cfg, data=leads, log=lambda *_: None)
    res = LeadScorer(b).score_frame(leads.head(30))
    assert res.ok and "score" in res.table and res.table["score"].between(0, 1).all()
    assert (res.table["points_forts"].str.len() > 0).any()


def test_training_from_sql_database(leads, config, tmp_path, monkeypatch):
    from dataclasses import replace

    import sqlalchemy as sa

    from leadscoring.data import load_training_data
    url = f"sqlite:///{tmp_path / 'crm.db'}"
    leads.to_sql("leads", sa.create_engine(url), index=False)
    monkeypatch.setenv("CRM_URL", url)
    cfg = replace(config, source=replace(config.source, sql_url="env:CRM_URL", table="leads"))
    df = load_training_data(cfg)
    assert len(df) == len(leads) and set(df.columns) == set(leads.columns)
