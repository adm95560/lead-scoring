"""Vérification d'un fichier de prospects avant le scoring.

Rien n'est ignoré en silence : chaque problème est remonté avec un niveau (erreur bloquante ou
avertissement) et un message lisible par un utilisateur non technique.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

import pandas as pd

from .schema import MISSING, OTHER, Schema, clean_categorical, to_numeric


@dataclass
class Issue:
    level: str        # "erreur" ou "avertissement"
    column: str | None
    message: str


@dataclass
class ValidationReport:
    issues: list[Issue] = field(default_factory=list)
    renamed: dict[str, str] = field(default_factory=dict)   # nom dans le fichier → nom attendu
    n_rows: int = 0

    @property
    def ok(self) -> bool:
        return not self.errors

    @property
    def errors(self) -> list[Issue]:
        return [i for i in self.issues if i.level == "erreur"]

    @property
    def warnings(self) -> list[Issue]:
        return [i for i in self.issues if i.level == "avertissement"]

    def add(self, level: str, column: str | None, message: str) -> None:
        self.issues.append(Issue(level, column, message))

    def to_dict(self) -> dict:
        return {"ok": self.ok, "n_lignes": self.n_rows, "colonnes_renommees": self.renamed,
                "problemes": [i.__dict__ for i in self.issues]}


def normalize(name: str) -> str:
    """'Âge Client' → 'ageclient' : pour reconnaître une colonne malgré la casse, les accents, les espaces."""
    name = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]", "", name.lower())


def map_columns(df: pd.DataFrame, schema: Schema, mapping: dict[str, str] | None = None) -> tuple[pd.DataFrame, dict]:
    """Renomme les colonnes du fichier vers les noms attendus.

    Ordre de priorité : correspondance manuelle (`mapping`), nom exact, alias de la configuration,
    puis nom « normalisé » (casse, accents, espaces et ponctuation ignorés).
    """
    expected = schema.features + ([schema.id_column] if schema.id_column else [])
    renamed: dict[str, str] = {}
    mapping = {k: v for k, v in (mapping or {}).items() if v and k in df.columns}
    renamed.update(mapping)
    taken = set(mapping.values())
    available = [c for c in df.columns if c not in mapping]
    by_norm = {}
    for c in available:
        by_norm.setdefault(normalize(c), c)
    for col in expected:
        if col in taken or col in available:
            continue
        candidates = [col, *schema.aliases.get(col, [])]
        for cand in candidates:
            hit = next((c for c in available if c == cand), None) or by_norm.get(normalize(cand))
            if hit and hit not in renamed and hit not in expected:
                renamed[hit] = col
                taken.add(col)
                break
    return df.rename(columns=renamed), renamed


def validate(df: pd.DataFrame, schema: Schema, mapping: dict[str, str] | None = None,
             allow_missing_columns: bool = False) -> tuple[pd.DataFrame, ValidationReport]:
    """Vérifie et aligne un fichier de prospects sur le schéma du modèle."""
    report = ValidationReport(n_rows=len(df))
    if df.empty:
        report.add("erreur", None, "Le fichier ne contient aucune ligne.")
        return df, report
    df, renamed = map_columns(df, schema, mapping)
    report.renamed = renamed
    for src, dst in renamed.items():
        report.add("avertissement", dst, f"La colonne « {src} » est utilisée comme « {dst} ».")

    missing = [c for c in schema.features if c not in df.columns]
    if missing:
        share = len(missing) / len(schema.features)
        names = ", ".join(f"`{c}`" for c in missing)
        if allow_missing_columns and share <= 0.5:
            report.add("avertissement", None,
                       f"Colonnes absentes, traitées comme non renseignées : {names}. Les scores seront moins fiables.")
        else:
            report.add("erreur", None, f"Colonnes manquantes : {names}.")
            return df, report

    for col in schema.numeric:
        if col not in df:
            continue
        raw = df[col]
        conv = to_numeric(raw)
        bad = int((conv.isna() & raw.notna() & (raw.astype(str).str.strip() != "")).sum())
        if bad:
            examples = ", ".join(map(str, raw[conv.isna() & raw.notna()].astype(str).unique()[:3]))
            level = "erreur" if bad == len(df) else "avertissement"
            report.add(level, col, f"{bad} valeur(s) non numérique(s) dans `{col}` (ex. : {examples}), "
                                   "traitées comme non renseignées.")
        values = conv
        if col in schema.sentinels:
            values = values.mask(values == float(schema.sentinels[col]["value"]))
        rng = schema.numeric_ranges.get(col) or {}
        if rng and values.notna().any():
            out = int(((values < rng["min"]) | (values > rng["max"])).sum())
            if out:
                report.add("avertissement", col,
                           f"{out} valeur(s) de `{col}` hors de la plage vue à l'entraînement "
                           f"[{rng['min']:g} ; {rng['max']:g}] : le score est extrapolé.")

    for col in schema.categorical:
        if col not in df:
            continue
        values = clean_categorical(df[col])
        known = set(schema.categories[col]) - {OTHER}
        unknown = values[~values.isin(known) & (values != MISSING)]
        if len(unknown):
            top = unknown.value_counts().head(4)
            ex = ", ".join(f"« {v} » ({n})" for v, n in top.items())
            dest = f"« {OTHER} »" if OTHER in schema.categories[col] else "« sans effet »"
            share = len(unknown) / len(values)
            level = "erreur" if share > 0.5 and len(values) >= 20 else "avertissement"
            hint = " Le format des valeurs ne correspond pas à la base d'entraînement ?" if level == "erreur" else ""
            report.add(level, col, f"{len(unknown)} valeur(s) inconnue(s) dans `{col}` : {ex}. "
                                   f"Elles sont traitées comme {dest}.{hint}")

    present = [c for c in schema.features if c in df.columns]
    empty_rows = int(df[present].isna().all(axis=1).sum()) if present else 0
    if empty_rows:
        report.add("avertissement", None, f"{empty_rows} ligne(s) entièrement vide(s).")
    if schema.id_column and schema.id_column in df:
        dup = int(df[schema.id_column].duplicated().sum())
        if dup:
            report.add("avertissement", schema.id_column, f"{dup} identifiant(s) en double dans `{schema.id_column}`.")
    return df, report
