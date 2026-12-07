"""Chargement des données et préparation des variables.

Une seule source de vérité pour l'entraînement, le notebook et l'application :
toutes les transformations passent par ce fichier.
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "bank-additional-full.csv.gz"

TARGET = "y"

# Variables connues AVANT d'appeler le prospect : c'est tout ce que le modèle a le droit d'utiliser.
# `duration` (durée de l'appel) est volontairement exclue : on ne la connaît qu'une fois l'appel
# terminé, donc l'utiliser serait de la "fuite de données" (le modèle tricherait).
CATEGORICAL = [
    "job", "marital", "education", "default", "housing", "loan",
    "contact", "month", "day_of_week", "poutcome",
]
NUMERIC = [
    "age", "campaign", "previous", "deja_contacte", "jours_depuis_contact",
    "emp.var.rate", "cons.price.idx", "cons.conf.idx", "euribor3m", "nr.employed",
]
FEATURES = CATEGORICAL + NUMERIC

# Colonnes qu'un fichier de prospects doit contenir pour être scoré.
INPUT_COLUMNS = [
    "age", "job", "marital", "education", "default", "housing", "loan",
    "contact", "month", "day_of_week", "campaign", "pdays", "previous", "poutcome",
    "emp.var.rate", "cons.price.idx", "cons.conf.idx", "euribor3m", "nr.employed",
]

# Noms lisibles pour l'application et les graphiques.
LABELS = {
    "age": "Âge",
    "job": "Métier",
    "marital": "Situation familiale",
    "education": "Niveau d'études",
    "default": "Défaut de crédit",
    "housing": "Prêt immobilier",
    "loan": "Prêt personnel",
    "contact": "Canal de contact",
    "month": "Mois de l'appel",
    "day_of_week": "Jour de l'appel",
    "poutcome": "Résultat de la campagne précédente",
    "campaign": "Nb d'appels dans cette campagne",
    "previous": "Nb de contacts avant cette campagne",
    "deja_contacte": "Déjà contacté lors d'une campagne précédente",
    "jours_depuis_contact": "Jours depuis le dernier contact",
    "emp.var.rate": "Variation de l'emploi (trimestre)",
    "cons.price.idx": "Indice des prix à la consommation",
    "cons.conf.idx": "Confiance des consommateurs",
    "euribor3m": "Taux Euribor 3 mois",
    "nr.employed": "Nombre d'employés (indicateur macro)",
}


def load_raw(path: Path = DATA_PATH) -> pd.DataFrame:
    return pd.read_csv(path, sep=";")


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    """Transforme un tableau brut (format UCI) en variables pour le modèle."""
    missing = [c for c in INPUT_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Colonnes manquantes : {', '.join(missing)}")
    out = df.copy()
    # Dans les données, pdays = 999 veut dire "jamais contacté". On sépare les deux informations
    # pour que le modèle ne prenne pas 999 pour un vrai nombre de jours.
    out["deja_contacte"] = (out["pdays"] != 999).astype(int)
    out["jours_depuis_contact"] = out["pdays"].where(out["pdays"] != 999, -1)
    for c in CATEGORICAL:
        out[c] = out[c].astype(str)
    return out[FEATURES]


def target(df: pd.DataFrame) -> pd.Series:
    return (df[TARGET] == "yes").astype(int)
