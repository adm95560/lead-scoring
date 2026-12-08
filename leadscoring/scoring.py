"""Score des prospects et explications (SHAP), pour n'importe quel modèle entraîné par le package."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .schema import Schema, prepare
from .validation import ValidationReport, validate


@dataclass
class ModelBundle:
    """Tout ce qu'il faut pour scorer : le schéma, le modèle, sa calibration et ses métriques."""

    schema: Schema
    pipeline: object
    calibrator: object
    model_kind: str
    metrics: dict
    meta: dict
    background: pd.DataFrame
    example: pd.DataFrame = field(default_factory=pd.DataFrame)
    # Scores bruts (triés) des prospects de test : la référence pour situer un nouveau prospect.
    reference: np.ndarray = field(default_factory=lambda: np.array([]))

    @classmethod
    def load(cls, path: str | Path) -> ModelBundle:
        path = Path(path)
        if path.is_dir():
            path = path / "model.joblib"
        bundle = joblib.load(path)
        if not isinstance(bundle, cls):
            raise TypeError(f"{path} n'est pas un modèle de ce projet : relancer l'entraînement "
                            "(python -m leadscoring train --config ...)")
        return bundle


def priority(percentile: float) -> str:
    """Priorité selon la position du prospect parmi les prospects de référence (période de test) :
    10 % les mieux notés → haute, 20 % suivants → moyenne.

    Le classement marche pour toutes les bases et même pour un seul prospect (appel depuis un CRM) ;
    une probabilité brute, elle, n'est fiable que si le taux de succès reste stable dans le temps
    (ce n'est pas le cas dans les données UCI : de 6 % à plus de 30 %).
    """
    if percentile >= 90:
        return "Haute"
    if percentile >= 70:
        return "Moyenne"
    return "Basse"


def captured_share(curve: list[dict], share_called: float) -> float:
    """Part des succès captés en contactant cette part des prospects, lue sur la courbe de gain de test."""
    return float(np.interp(share_called, [p["pct_appeles"] for p in curve], [p["pct_signatures"] for p in curve]))


class LeadScorer:
    def __init__(self, bundle: ModelBundle | str | Path):
        self.bundle = bundle if isinstance(bundle, ModelBundle) else ModelBundle.load(bundle)
        self.schema = self.bundle.schema
        self.prep = self.bundle.pipeline.named_steps["prep"]
        self.model = self.bundle.pipeline.named_steps["model"]
        self.base_rate = self.bundle.metrics["taux_signature_global"]
        # Les probabilités ne sont affichées que si le modèle a été recalibré (sinon : rang et score relatif).
        self.shows_probability = bool(self.bundle.metrics.get("score_probabilite", False))
        self._owner_matrix = self._build_owner_matrix()
        self._explainer = None

    # ---------- Correspondance colonnes encodées → variables d'origine ----------
    def _build_owner_matrix(self) -> np.ndarray:
        owners: list[str] = []
        for name, trans, cols in self.prep.transformers_:
            if name == "cat":
                for col, cats in zip(cols, trans.categories_, strict=True):
                    owners += [col] * len(cats)
            elif name == "num":
                owners += list(cols)
                if hasattr(trans, "named_steps"):   # indicateurs de valeur manquante (régression logistique)
                    ind = trans.named_steps["impute"].indicator_
                    if ind is not None:
                        owners += [cols[j] for j in ind.features_]
        features = self.schema.features
        m = np.zeros((len(owners), len(features)))
        for i, col in enumerate(owners):
            m[i, features.index(col)] = 1.0
        return m

    # ---------- Score ----------
    def check(self, df: pd.DataFrame, mapping: dict | None = None,
              allow_missing_columns: bool = False) -> tuple[pd.DataFrame, ValidationReport]:
        return validate(df, self.schema, mapping, allow_missing_columns)

    def percentile(self, raw: np.ndarray) -> np.ndarray:
        """Part (0-100) des prospects de référence moins bien notés que chacun de ces prospects."""
        ref = self.bundle.reference
        if not len(ref):
            return np.full(len(raw), np.nan)
        return 100 * np.searchsorted(ref, raw, side="right") / len(ref)

    def raw_score(self, df: pd.DataFrame) -> np.ndarray:
        return self.bundle.pipeline.predict_proba(prepare(df, self.schema))[:, 1]

    def score(self, df: pd.DataFrame) -> np.ndarray:
        """Probabilité calibrée de succès, pour un tableau déjà validé."""
        return np.clip(self.bundle.calibrator(self.raw_score(df)), 0, 1)

    # ---------- Explications ----------
    @property
    def unit(self) -> str:
        return "probabilité" if self.bundle.model_kind == "random_forest" else "log-odds"

    def contributions(self, df: pd.DataFrame) -> pd.DataFrame:
        """Contribution de chaque variable d'origine au score de chaque prospect."""
        encoded = self.prep.transform(prepare(df, self.schema))
        kind = self.bundle.model_kind
        if kind == "logistic":
            bg = self.prep.transform(self.bundle.background).mean(axis=0)
            values = (encoded - bg) * self.model.coef_[0]
        else:
            import shap
            if self._explainer is None:
                self._explainer = shap.TreeExplainer(self.model)
            values = self._explainer.shap_values(encoded)
            if isinstance(values, list):
                values = values[1]
            if values.ndim == 3:
                values = values[:, :, 1]
        return pd.DataFrame(values @ self._owner_matrix, columns=self.schema.features, index=df.index)

    def context_effect(self, contrib: pd.DataFrame) -> float:
        """Effet moyen des variables de contexte (communes à la campagne) sur le fichier."""
        if not self.schema.context:
            return 0.0
        return float(contrib[self.schema.context].sum(axis=1).mean())

    def describe(self, feature: str, row: pd.Series) -> str:
        s = self.schema
        label = s.label(feature)
        value = row.get(feature, np.nan)
        if pd.isna(value) or str(value).strip() == "":
            return f"{label} : non renseigné"
        if feature in s.sentinels:
            try:
                if float(str(value).replace(",", ".")) == float(s.sentinels[feature]["value"]):
                    return s.sentinels[feature].get("meaning") or f"{label} : non renseigné"
            except ValueError:
                pass
        value_txt = s.value_labels.get(feature, {}).get(str(value).strip())
        if value_txt is None:
            if feature in s.numeric:
                try:
                    v = float(str(value).replace(",", "."))
                    value_txt = f"{v:g}"
                except ValueError:
                    value_txt = str(value)
            else:
                value_txt = str(value)
        return f"{label} : {value_txt}"

    def reasons(self, df: pd.DataFrame, contrib: pd.DataFrame | None = None, top: int = 3) -> pd.DataFrame:
        """Les variables qui font le plus monter et le plus baisser le score de chaque prospect."""
        contrib = self.contributions(df) if contrib is None else contrib
        personal = contrib.drop(columns=self.schema.context)
        plus, moins = [], []
        for idx, row in personal.iterrows():
            ordered = row.sort_values()
            plus.append(" · ".join(self.describe(f, df.loc[idx]) for f, v in ordered[::-1][:top].items() if v > 0))
            moins.append(" · ".join(self.describe(f, df.loc[idx]) for f, v in ordered[:top].items() if v < 0))
        return pd.DataFrame({"points_forts": plus, "points_faibles": moins}, index=df.index)

    # ---------- Tout en un ----------
    def score_frame(self, df: pd.DataFrame, mapping: dict | None = None, allow_missing_columns: bool = False,
                    explain: bool = True) -> ScoreResult:
        """Valide, score et explique un fichier."""
        data, report = self.check(df, mapping, allow_missing_columns)
        if not report.ok:
            return ScoreResult(None, report, None, data)
        data = data.reset_index(drop=True)
        id_col = self.schema.id_column if self.schema.id_column in data else None
        if id_col is None:
            id_col = "id_prospect" if "id_prospect" in data else None
        ids = data[id_col].astype(str) if id_col else pd.Series([f"L{i + 1}" for i in range(len(data))])
        raw = self.raw_score(data)
        scores = np.clip(self.bundle.calibrator(raw), 0, 1)
        # Tri sur le score brut : la calibration (isotonique) crée des paliers qui écraseraient le classement.
        pct = self.percentile(raw)
        result = pd.DataFrame({"id_prospect": ids.values, "score": scores, "_brut": raw,
                               # 0-100 : 90 = mieux noté que 90 % des prospects de référence
                               "score_relatif": np.round(pct).astype(int), "priorite": [priority(p) for p in pct]})
        contrib = None
        if explain:
            contrib = self.contributions(data)
            result = result.join(self.reasons(data, contrib))
        result["_ligne"] = range(len(result))
        result = result.sort_values("_brut", ascending=False, kind="stable").drop(columns="_brut").reset_index(drop=True)
        result.insert(0, "rang", range(1, len(result) + 1))
        if not self.shows_probability:
            result = result.rename(columns={"score": "score_brut"})
        return ScoreResult(result, report, contrib, data)


@dataclass
class ScoreResult:
    table: pd.DataFrame | None        # liste triée : rang, id_prospect, score, priorite, points_forts/faibles, _ligne
    report: ValidationReport
    contributions: pd.DataFrame | None
    data: pd.DataFrame                # le fichier d'origine, colonnes renommées (index = _ligne)

    @property
    def ok(self) -> bool:
        return self.table is not None
