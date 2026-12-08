import numpy as np
import pandas as pd
import pytest

from leadscoring.config import from_dict
from leadscoring.training import train


def make_leads(n: int = 1500, seed: int = 0) -> pd.DataFrame:
    """Petite base fictive aux formats variés : texte, nombres, code sentinelle, date, identifiant."""
    rng = np.random.default_rng(seed)
    canal = rng.choice(["web", "salon", "tel"], n)
    visites = rng.poisson(3, n)
    jours = np.where(rng.random(n) < 0.5, -1, rng.integers(1, 200, n))
    logit = -1.5 + (canal == "salon") * 1.2 + 0.3 * visites + np.where(jours == -1, -0.5, 0.5)
    y = rng.random(n) < 1 / (1 + np.exp(-logit))
    return pd.DataFrame({
        "ref_lead": [f"L{i}" for i in range(n)],
        "date": pd.date_range("2024-01-01", periods=n, freq="h").strftime("%Y-%m-%d"),
        "canal": canal,
        "visites": visites,
        "jours_dernier_contact": jours,
        "taille": rng.choice(["PME", "ETI", "GE"], n),
        "resultat": np.where(y, "oui", "non"),
    })


CONFIG = {
    "name": "test_leads",
    "target": {"column": "resultat", "positive": ["oui"]},
    "sentinels": {"jours_dernier_contact": {"value": -1, "meaning": "Jamais contacté"}},
    "aliases": {"canal": ["source"]},
    "labels": {"visites": "Visites du site"},
    "split": {"method": "temporal", "order_by": "date", "cv_folds": 3},
    "models": ["logistic", "xgboost"],
    "deploy_model": "xgboost",
    "calibration": "none",
}


@pytest.fixture(scope="session")
def leads() -> pd.DataFrame:
    return make_leads()


@pytest.fixture(scope="session")
def config():
    return from_dict(CONFIG)


@pytest.fixture(scope="session")
def bundle(leads, config):
    return train(config, data=leads, log=lambda *_: None)
