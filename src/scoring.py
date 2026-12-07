"""Score des prospects et explications (SHAP), utilisés par l'application et le notebook."""
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap

sys.path.insert(0, str(Path(__file__).resolve().parent))
from features import CATEGORICAL, FEATURES, LABELS, NUMERIC, ROOT, prepare  # noqa: E402

MODEL_PATH = ROOT / "models" / "model.joblib"
MACRO = ["emp.var.rate", "cons.price.idx", "cons.conf.idx", "euribor3m", "nr.employed"]

# Traduction des valeurs les plus courantes, pour des explications lisibles par un commercial.
VALUE_LABELS = {
    "poutcome": {"success": "succès", "failure": "échec", "nonexistent": "aucune"},
    "contact": {"cellular": "portable", "telephone": "fixe"},
    "month": {"jan": "janvier", "feb": "février", "mar": "mars", "apr": "avril", "may": "mai", "jun": "juin",
              "jul": "juillet", "aug": "août", "sep": "septembre", "oct": "octobre", "nov": "novembre",
              "dec": "décembre"},
    "day_of_week": {"mon": "lundi", "tue": "mardi", "wed": "mercredi", "thu": "jeudi", "fri": "vendredi"},
    "default": {"no": "non", "yes": "oui", "unknown": "inconnu"},
    "housing": {"no": "non", "yes": "oui", "unknown": "inconnu"},
    "loan": {"no": "non", "yes": "oui", "unknown": "inconnu"},
    "job": {"student": "étudiant", "retired": "retraité", "blue-collar": "ouvrier", "admin.": "employé administratif",
            "technician": "technicien", "services": "services", "management": "cadre", "entrepreneur": "entrepreneur",
            "self-employed": "indépendant", "housemaid": "employé de maison", "unemployed": "sans emploi",
            "unknown": "inconnu"},
    "marital": {"married": "marié(e)", "single": "célibataire", "divorced": "divorcé(e)", "unknown": "inconnu"},
}


class LeadScorer:
    def __init__(self, model_path: Path = MODEL_PATH):
        self.pipeline = joblib.load(model_path)
        self.prep = self.pipeline.named_steps["prep"]
        self.model = self.pipeline.named_steps["model"]
        self.explainer = shap.TreeExplainer(self.model)
        # Chaque colonne encodée (ex. "job = student") est rattachée à sa variable d'origine ("job"),
        # pour additionner les contributions et donner une explication par variable.
        owners = []
        encoder = self.prep.named_transformers_["cat"]
        for col, cats in zip(CATEGORICAL, encoder.categories_):
            owners += [col] * len(cats)
        owners += NUMERIC
        self.owner_matrix = np.zeros((len(owners), len(FEATURES)))
        for i, col in enumerate(owners):
            self.owner_matrix[i, FEATURES.index(col)] = 1.0

    def score(self, raw: pd.DataFrame) -> np.ndarray:
        return self.pipeline.predict_proba(prepare(raw))[:, 1]

    def contributions(self, raw: pd.DataFrame) -> pd.DataFrame:
        """Contribution SHAP de chaque variable d'origine, par prospect (en log-odds)."""
        encoded = self.prep.transform(prepare(raw))
        values = self.explainer.shap_values(encoded)
        return pd.DataFrame(values @ self.owner_matrix, columns=FEATURES, index=raw.index)

    def context_effect(self, raw: pd.DataFrame) -> float:
        """Effet moyen du contexte économique sur le score du fichier (en log-odds)."""
        return float(self.contributions(raw)[MACRO].sum(axis=1).mean())

    @staticmethod
    def describe(feature: str, row: pd.Series) -> str:
        if feature in ("deja_contacte", "jours_depuis_contact"):
            if row["pdays"] == 999:
                return "Jamais contacté lors d'une campagne précédente"
            return f"Dernier contact il y a {int(row['pdays'])} jours"
        value = row[feature]
        value = VALUE_LABELS.get(feature, {}).get(str(value), value)
        return f"{LABELS.get(feature, feature)} : {value}"

    def reasons(self, raw: pd.DataFrame, top: int = 3) -> pd.DataFrame:
        """Les variables qui font le plus monter et le plus baisser le score de chaque prospect."""
        contrib = self.contributions(raw)
        # Les deux variables "contact précédent" décrivent la même chose : on les additionne.
        contrib["deja_contacte"] = contrib["deja_contacte"] + contrib["jours_depuis_contact"]
        contrib = contrib.drop(columns="jours_depuis_contact")
        # Le contexte économique est le même pour tous les prospects appelés à une même date : il ne
        # dit rien sur le prospect lui-même et le commercial ne peut pas agir dessus. On le retire des
        # explications individuelles (l'application l'affiche à part, pour tout le fichier).
        contrib = contrib.drop(columns=MACRO)
        plus, moins = [], []
        for idx, row in contrib.iterrows():
            ordered = row.sort_values()
            plus.append(" · ".join(self.describe(f, raw.loc[idx]) for f, v in ordered[::-1][:top].items() if v > 0))
            moins.append(" · ".join(self.describe(f, raw.loc[idx]) for f, v in ordered[:top].items() if v < 0))
        return pd.DataFrame({"points_forts": plus, "points_faibles": moins}, index=raw.index)
