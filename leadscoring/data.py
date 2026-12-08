"""Lecture des données depuis un fichier (CSV, Excel, Parquet, JSON) ou une base SQL."""
from __future__ import annotations

import csv
import io
import os
import re
from pathlib import Path

import pandas as pd

from .config import ConfigError, DatasetConfig, SourceConfig

SUPPORTED = (".csv", ".txt", ".csv.gz", ".gz", ".xlsx", ".xls", ".parquet", ".json")


def _sniff_sep(sample: str) -> str:
    first = sample.splitlines()[0] if sample else ""
    try:
        return csv.Sniffer().sniff(first, delimiters=";,\t|").delimiter
    except csv.Error:
        return max(";,\t|", key=first.count)


def _decode(data: bytes) -> str:
    for enc in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            return data.decode(enc)
        except UnicodeDecodeError:
            continue
    raise ValueError("Encodage du fichier non reconnu")


def read_bytes(data: bytes, filename: str, sep: str | None = None, sheet=None) -> pd.DataFrame:
    """Lit un fichier déposé (application, API) à partir de son contenu et de son nom."""
    name = filename.lower()
    if name.endswith((".xlsx", ".xls")):
        return pd.read_excel(io.BytesIO(data), sheet_name=sheet or 0)
    if name.endswith(".parquet"):
        return pd.read_parquet(io.BytesIO(data))
    if name.endswith(".json"):
        return pd.read_json(io.BytesIO(data))
    if name.endswith(".gz"):
        import gzip
        data = gzip.decompress(data)
    text = _decode(data)
    sep = sep or _sniff_sep(text[:10_000])
    # Les CSV "à la française" utilisent ";" comme séparateur et "," comme décimale.
    decimal = "," if sep == ";" and re.search(r"\d,\d", text[:10_000]) else "."
    return pd.read_csv(io.StringIO(text), sep=sep, decimal=decimal)


def read_file(path: str | Path, sep: str | None = None, sheet=None) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Fichier introuvable : {path}")
    if not path.name.lower().endswith(SUPPORTED):
        raise ValueError(f"Format non pris en charge : {path.name} (formats acceptés : {', '.join(SUPPORTED)})")
    return read_bytes(path.read_bytes(), path.name, sep=sep, sheet=sheet)


def read_sql(url: str, query: str | None = None, table: str | None = None) -> pd.DataFrame:
    """Lit une table ou une requête. L'URL peut être "env:NOM_VARIABLE" pour ne pas écrire le mot de passe."""
    from sqlalchemy import create_engine, text

    if url.startswith("env:"):
        var = url[4:]
        url = os.environ.get(var, "")
        if not url:
            raise ConfigError(f"La variable d'environnement {var} (URL de la base) n'est pas définie")
    if not query and not table:
        raise ConfigError("Pour une source SQL, préciser 'query' ou 'table'")
    engine = create_engine(url)
    with engine.connect() as conn:
        if query:
            return pd.read_sql(text(query), conn)
        return pd.read_sql_table(table, conn)


def load_source(source: SourceConfig, base_dir: Path) -> pd.DataFrame:
    if source.sql_url:
        return read_sql(source.sql_url, source.query, source.table)
    path = source.resolved_path(base_dir)
    if path is None:
        raise ConfigError("La source doit préciser 'path' (fichier) ou 'sql_url' (base de données)")
    return read_file(path, sep=source.sep, sheet=source.sheet)


def load_training_data(cfg: DatasetConfig, override: str | None = None) -> pd.DataFrame:
    """Charge les données d'entraînement ; `override` remplace la source (chemin de fichier ou URL SQL)."""
    if override:
        if "://" in override or override.startswith("env:"):
            return read_sql(override, cfg.source.query, cfg.source.table)
        return read_file(override, sep=cfg.source.sep, sheet=cfg.source.sheet)
    return load_source(cfg.source, cfg.base_dir)
