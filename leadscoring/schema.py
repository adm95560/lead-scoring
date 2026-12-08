"""Schéma d'une base : quelles colonnes le modèle utilise, de quel type, avec quelles valeurs connues.

Le schéma est déduit une fois des données d'entraînement (en suivant la configuration), puis
enregistré avec le modèle. Au moment du scoring, c'est lui qui dit ce qu'un fichier doit contenir.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from .config import ConfigError, DatasetConfig

MISSING = "(non renseigné)"
OTHER = "(autre)"


@dataclass
class Schema:
    target: str
    positive: list[Any]
    categorical: list[str]
    numeric: list[str]
    categories: dict[str, list[str]]
    numeric_ranges: dict[str, dict[str, float]]
    id_column: str | None = None
    sentinels: dict[str, dict[str, Any]] = field(default_factory=dict)
    context: list[str] = field(default_factory=list)
    aliases: dict[str, list[str]] = field(default_factory=dict)
    labels: dict[str, str] = field(default_factory=dict)
    value_labels: dict[str, dict[str, str]] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)   # décisions prises automatiquement, à afficher

    @property
    def features(self) -> list[str]:
        return self.categorical + self.numeric

    def label(self, col: str) -> str:
        return self.labels.get(col) or col.replace("_", " ").replace(".", " ").strip().capitalize()

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> Schema:
        return cls(**d)


def _is_positive(values: pd.Series, positive: list[Any]) -> pd.Series:
    pos = {str(p).strip().lower() for p in positive}
    return values.map(lambda v: str(v).strip().lower() in pos).astype(int)


def make_target(df: pd.DataFrame, target: str, positive: list[Any]) -> pd.Series:
    if target not in df.columns:
        raise ConfigError(f"La colonne cible '{target}' n'existe pas. Colonnes disponibles : {', '.join(df.columns)}")
    y = _is_positive(df[target], positive)
    n_pos = int(y.sum())
    if n_pos == 0 or n_pos == len(y):
        seen = ", ".join(map(str, df[target].dropna().unique()[:10]))
        raise ConfigError(
            f"La cible '{target}' n'a qu'une seule classe avec positive={positive}. Valeurs trouvées : {seen}. "
            "Corriger 'target.positive' dans la configuration."
        )
    if n_pos < 30:
        raise ConfigError(f"Seulement {n_pos} succès dans '{target}' : il en faut au moins 30 pour entraîner un modèle.")
    return y


def _numeric_share(s: pd.Series) -> float:
    s = s.dropna()
    if s.empty:
        return 0.0
    if pd.api.types.is_numeric_dtype(s):
        return 1.0
    conv = pd.to_numeric(s.astype(str).str.replace(",", ".", regex=False).str.strip(), errors="coerce")
    return float(conv.notna().mean())


def _looks_like_date(s: pd.Series) -> bool:
    if pd.api.types.is_datetime64_any_dtype(s):
        return True
    if pd.api.types.is_numeric_dtype(s):
        return False
    sample = s.dropna().astype(str).head(200)
    if sample.empty or not sample.str.contains(r"\d{2,4}[-/]\d{1,2}[-/]\d{1,4}").mean() > 0.9:
        return False
    return pd.to_datetime(sample, errors="coerce", format="mixed").notna().mean() > 0.9


def to_numeric(s: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(s):
        return s.astype(float)
    return pd.to_numeric(s.astype(str).str.replace(",", ".", regex=False).str.strip()
                         .replace({"": None, "nan": None, "None": None}), errors="coerce")


def infer_schema(df: pd.DataFrame, cfg: DatasetConfig) -> Schema:
    """Déduit le schéma à partir des données d'entraînement et de la configuration."""
    notes: list[str] = []
    blocked = {cfg.target.column, *cfg.exclude}
    if cfg.id_column:
        blocked.add(cfg.id_column)
    missing_conf = [c for c in [*(cfg.categorical or []), *(cfg.numeric or []), *cfg.context, *cfg.sentinels]
                    if c not in df.columns]
    if missing_conf:
        raise ConfigError(f"Colonnes citées dans la configuration mais absentes des données : {', '.join(missing_conf)}")
    if cfg.split.order_by and cfg.split.order_by not in blocked:
        blocked.add(cfg.split.order_by)
        notes.append(f"`{cfg.split.order_by}` sert à ordonner les données dans le temps : elle n'est pas utilisée comme variable.")

    id_column = cfg.id_column
    categorical, numeric = list(cfg.categorical or []), list(cfg.numeric or [])
    forced = set(categorical) | set(numeric)
    auto = cfg.categorical is None or cfg.numeric is None
    for col in df.columns:
        if col in blocked or col in forced or not auto:
            continue
        s = df[col]
        n_unique = s.nunique(dropna=True)
        name = col.lower()
        if s.nunique(dropna=False) <= 1:   # « une valeur ou vide » reste informatif : on le garde
            notes.append(f"`{col}` est ignorée : une seule valeur dans toute la base.")
            continue
        if s.isna().mean() > 0.95:
            notes.append(f"`{col}` est ignorée : plus de 95 % de valeurs manquantes.")
            continue
        if n_unique == len(s) and (re.search(r"(^|[_\s.])(id|identifiant|code|ref)([_\s.]|$)", name) or not
                                   pd.api.types.is_float_dtype(s)):
            if id_column is None:
                id_column = col
                notes.append(f"`{col}` est détectée comme identifiant (une valeur différente par ligne).")
            else:
                notes.append(f"`{col}` est ignorée : une valeur différente par ligne, comme un identifiant.")
            continue
        if _looks_like_date(s):
            notes.append(f"`{col}` est ignorée : c'est une date. Pour un split temporel, la citer dans `split.order_by`.")
            continue
        if _numeric_share(s) >= 0.95 and cfg.numeric is None:
            numeric.append(col)
        elif cfg.categorical is None:
            if n_unique > 100 and n_unique / max(1, s.notna().sum()) > 0.5:
                notes.append(f"`{col}` est ignorée : texte libre ({n_unique} valeurs différentes).")
                continue
            categorical.append(col)

    if not categorical and not numeric:
        raise ConfigError("Aucune variable utilisable trouvée dans les données.")
    for col in cfg.context:
        if col not in categorical + numeric:
            raise ConfigError(f"La variable de contexte `{col}` n'est pas utilisée par le modèle (exclue ?)")

    categories: dict[str, list[str]] = {}
    for col in categorical:
        counts = clean_categorical(df[col]).value_counts()
        frequent = [str(v) for v, n in counts.items() if n >= cfg.min_category_count]
        rare = len(counts) - len(frequent)
        if rare:
            notes.append(f"`{col}` : {rare} catégorie(s) rare(s) regroupée(s) dans « {OTHER} ».")
            frequent.append(OTHER)
        categories[col] = sorted(frequent)

    ranges: dict[str, dict[str, float]] = {}
    for col in numeric:
        values = to_numeric(df[col])
        if col in cfg.sentinels:
            values = values.mask(values == float(cfg.sentinels[col]["value"]))
        values = values.dropna()
        ranges[col] = {"min": float(values.min()), "max": float(values.max()),
                       "p01": float(values.quantile(0.01)), "p99": float(values.quantile(0.99))} if len(values) else {}

    return Schema(
        target=cfg.target.column, positive=list(cfg.target.positive), categorical=categorical, numeric=numeric,
        categories=categories, numeric_ranges=ranges, id_column=id_column, sentinels=dict(cfg.sentinels),
        context=list(cfg.context), aliases={k: list(v) for k, v in cfg.aliases.items()}, labels=dict(cfg.labels),
        value_labels={k: {str(a): str(b) for a, b in v.items()} for k, v in cfg.value_labels.items()}, notes=notes,
    )


def clean_categorical(s: pd.Series) -> pd.Series:
    out = s.astype("string").str.strip()
    return out.fillna(MISSING).replace({"": MISSING, "nan": MISSING}).astype(str)


def prepare(df: pd.DataFrame, schema: Schema) -> pd.DataFrame:
    """Transforme un tableau (déjà validé) en variables pour le modèle.

    - catégories : texte nettoyé ; valeurs rares ou jamais vues → « (autre) »
    - nombres : conversion (accepte « 1,5 ») ; valeurs « codes » (ex. 999) → manquant
    """
    out = pd.DataFrame(index=df.index)
    for col in schema.categorical:
        values = clean_categorical(df[col]) if col in df else pd.Series(MISSING, index=df.index)
        known = set(schema.categories[col])
        fallback = OTHER if OTHER in known else MISSING
        out[col] = values.where(values.isin(known), fallback)
    for col in schema.numeric:
        values = to_numeric(df[col]) if col in df else pd.Series(np.nan, index=df.index)
        if col in schema.sentinels:
            values = values.mask(values == float(schema.sentinels[col]["value"]))
        out[col] = values.astype(float)
    return out[schema.features]


def leakage_suspects(df: pd.DataFrame, y: pd.Series, schema: Schema, threshold: float = 0.95) -> list[str]:
    """Repère les colonnes qui prédisent la cible « trop bien » à elles seules : souvent une information
    connue seulement après coup (durée d'appel, montant signé...). À exclure dans la configuration."""
    from sklearn.metrics import roc_auc_score

    X = prepare(df, schema)
    suspects = []
    for col in schema.features:
        x = X[col]
        signals = []
        if col in schema.numeric:
            signals.append(x.isna().astype(float))                    # « renseigné seulement si succès »
            if x.notna().any():
                signals.append(x.fillna(x.median()))
        else:
            signals.append(x.map(y.groupby(x).mean()))               # taux de succès par catégorie
        filled = x.notna() if col in schema.numeric else (x != MISSING)
        if 0.02 <= filled.mean() <= 0.98:
            rate = y[filled].mean()
            if rate >= 0.98 or rate <= 0.02:    # renseignée presque uniquement pour les succès (ou les échecs)
                suspects.append(col)
                continue
        for sig in signals:
            if sig.nunique() < 2:
                continue
            auc = roc_auc_score(y, sig)
            if max(auc, 1 - auc) >= threshold:
                suspects.append(col)
                break
    return suspects
