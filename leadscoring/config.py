"""Configuration d'une base de prospects.

Chaque base (UCI Bank Marketing, export CRM, table SQL…) est décrite par un petit fichier YAML :
où trouver les données, quelle colonne est la cible, quelles colonnes exclure, etc.
Tout ce qui n'est pas précisé est déduit automatiquement des données.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]


class ConfigError(ValueError):
    """Le fichier de configuration est incomplet ou incohérent."""


@dataclass
class SourceConfig:
    """Où lire les données d'entraînement : un fichier ou une base SQL."""

    path: str | None = None          # CSV, CSV.GZ, Excel, Parquet ou JSON
    sep: str | None = None           # séparateur CSV (détecté automatiquement si absent)
    sheet: str | int | None = None   # feuille Excel
    sql_url: str | None = None       # ex. postgresql://user:mdp@hote/base (ou variable d'env, voir data.py)
    query: str | None = None         # requête SQL, ou...
    table: str | None = None         # ...nom de table

    def resolved_path(self, base_dir: Path) -> Path | None:
        if self.path is None:
            return None
        p = Path(self.path)
        return p if p.is_absolute() else (base_dir / p)


@dataclass
class TargetConfig:
    column: str
    positive: list[Any] = field(default_factory=lambda: [1, "1", "yes", "oui", "true", "True", True])


@dataclass
class SplitConfig:
    method: str = "random"           # "random" (stratifié) ou "temporal" (on teste sur les plus récents)
    order_by: str | None = None      # colonne de date pour le split temporel (sinon : ordre des lignes)
    test_size: float = 0.2
    cv_folds: int = 5


@dataclass
class DatasetConfig:
    name: str
    target: TargetConfig
    source: SourceConfig = field(default_factory=SourceConfig)
    title: str | None = None
    description: str | None = None
    id_column: str | None = None
    # Colonnes à ne jamais utiliser : identifiants, informations connues seulement après l'appel
    # (fuite de données), ou variables jugées non pertinentes.
    exclude: list[str] = field(default_factory=list)
    # Laisser vide pour une détection automatique des types.
    categorical: list[str] | None = None
    numeric: list[str] | None = None
    # Valeurs "codes" qui signifient en réalité une absence d'information, ex. pdays = 999.
    # {colonne: {value: 999, meaning: "Jamais contacté"}}
    sentinels: dict[str, dict[str, Any]] = field(default_factory=dict)
    # Variables communes à toute une campagne (ex. indicateurs économiques) : elles ne disent rien
    # sur le prospect, on les sort des explications individuelles.
    context: list[str] = field(default_factory=list)
    # Autres noms acceptés pour une colonne au moment du scoring : {age: ["Age", "âge client"]}
    aliases: dict[str, list[str]] = field(default_factory=dict)
    labels: dict[str, str] = field(default_factory=dict)
    value_labels: dict[str, dict[str, str]] = field(default_factory=dict)
    split: SplitConfig = field(default_factory=SplitConfig)
    calibration: str = "isotonic"    # "isotonic", "sigmoid" ou "none"
    models: list[str] = field(default_factory=lambda: ["logistic", "random_forest", "xgboost"])
    # "auto" = meilleure AUC en validation croisée ; ou un nom de modèle pour l'imposer
    # (seul "xgboost" peut être exporté vers le site statique docs/).
    deploy_model: str = "auto"
    min_category_count: int = 20     # catégories plus rares regroupées dans "autre"
    base_dir: Path = ROOT            # dossier de référence pour les chemins relatifs

    @property
    def display_title(self) -> str:
        return self.title or self.name

    def check(self) -> None:
        if self.split.method not in ("random", "temporal"):
            raise ConfigError(f"split.method doit valoir 'random' ou 'temporal', pas '{self.split.method}'")
        if self.calibration not in ("isotonic", "sigmoid", "none"):
            raise ConfigError(f"calibration doit valoir 'isotonic', 'sigmoid' ou 'none', pas '{self.calibration}'")
        unknown = set(self.models) - {"logistic", "random_forest", "xgboost"}
        if unknown:
            raise ConfigError(f"Modèles inconnus : {', '.join(sorted(unknown))}")
        if self.deploy_model != "auto" and self.deploy_model not in self.models:
            raise ConfigError(f"deploy_model '{self.deploy_model}' doit faire partie de 'models' ou valoir 'auto'")
        if not 0 < self.split.test_size < 1:
            raise ConfigError("split.test_size doit être entre 0 et 1")
        for col, s in self.sentinels.items():
            if "value" not in s:
                raise ConfigError(f"sentinels.{col} doit contenir une clé 'value'")


def _build(cls, data: dict | None, where: str):
    data = dict(data or {})
    known = set(cls.__dataclass_fields__)
    extra = set(data) - known
    if extra:
        raise ConfigError(f"Clés inconnues dans {where} : {', '.join(sorted(extra))}")
    return cls(**data)


def from_dict(data: dict, base_dir: Path = ROOT) -> DatasetConfig:
    data = dict(data)
    if "name" not in data:
        raise ConfigError("La clé 'name' est obligatoire")
    target = data.pop("target", None)
    if isinstance(target, str):
        target = {"column": target}
    if not target or "column" not in target:
        raise ConfigError("La clé 'target.column' est obligatoire")
    if "positive" in target and not isinstance(target["positive"], list):
        target["positive"] = [target["positive"]]
    cfg = _build(DatasetConfig, {
        **data,
        "target": _build(TargetConfig, target, "target"),
        "source": _build(SourceConfig, data.get("source"), "source"),
        "split": _build(SplitConfig, data.get("split"), "split"),
        "base_dir": Path(base_dir),
    }, "la configuration")
    cfg.check()
    return cfg


def load_config(path: str | Path) -> DatasetConfig:
    path = Path(path)
    if not path.exists():
        raise ConfigError(f"Fichier de configuration introuvable : {path}")
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    # Les chemins relatifs sont résolus depuis la racine du projet si le fichier est dans configs/.
    base_dir = path.resolve().parent
    if base_dir.name == "configs":
        base_dir = base_dir.parent
    return from_dict(data, base_dir=base_dir)
