"""Entraînement, comparaison et calibration des modèles, pour n'importe quelle base configurée."""
from __future__ import annotations

import json
import platform
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, TimeSeriesSplit, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from . import __version__
from .config import ConfigError, DatasetConfig
from .data import load_training_data
from .schema import Schema, infer_schema, leakage_suspects, make_target, prepare

if TYPE_CHECKING:
    from .scoring import ModelBundle

SEED = 42
MODEL_NAMES = {"logistic": "Régression logistique", "random_forest": "Random Forest", "xgboost": "XGBoost"}


def build_pipeline(kind: str, schema: Schema, pos_weight: float = 1.0) -> Pipeline:
    onehot = OneHotEncoder(categories=[schema.categories[c] for c in schema.categorical],
                           handle_unknown="ignore", sparse_output=False)
    if kind == "logistic":
        num = Pipeline([("impute", SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True)),
                        ("scale", StandardScaler())])
        model = LogisticRegression(max_iter=3000)
    elif kind == "random_forest":
        num = "passthrough"   # les forêts de scikit-learn gèrent les valeurs manquantes
        model = RandomForestClassifier(n_estimators=400, min_samples_leaf=20, n_jobs=-1, random_state=SEED)
    elif kind == "xgboost":
        num = "passthrough"   # XGBoost apprend lui-même où envoyer les valeurs manquantes
        model = XGBClassifier(n_estimators=400, learning_rate=0.03, max_depth=4, subsample=0.8,
                              colsample_bytree=0.8, eval_metric="logloss", random_state=SEED, n_jobs=-1)
    else:
        raise ConfigError(f"Modèle inconnu : {kind}")
    transformers = []
    if schema.categorical:
        transformers.append(("cat", onehot, schema.categorical))
    if schema.numeric:
        transformers.append(("num", num, schema.numeric))
    return Pipeline([("prep", ColumnTransformer(transformers)), ("model", model)])


def gain_curve(y_true: np.ndarray, scores: np.ndarray, steps: int = 20) -> list[dict]:
    """Part des succès obtenus en contactant les X % de prospects les mieux notés."""
    order = np.argsort(-scores, kind="stable")
    y_sorted = np.asarray(y_true)[order]
    total = max(1, y_sorted.sum())
    points = [{"pct_appeles": 0.0, "pct_signatures": 0.0}]
    for i in range(1, steps + 1):
        k = int(round(len(y_sorted) * i / steps))
        points.append({"pct_appeles": i / steps, "pct_signatures": float(y_sorted[:k].sum() / total)})
    return points


class Calibrator:
    """Recale les probabilités brutes du modèle pour qu'un score de 30 % signifie bien ~30 % de succès."""

    def __init__(self, method: str):
        self.method = method
        self.model = None

    def fit(self, raw: np.ndarray, y: np.ndarray) -> Calibrator:
        if self.method == "isotonic":
            self.model = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(raw, y)
        elif self.method == "sigmoid":
            self.model = LogisticRegression().fit(_logit(raw).reshape(-1, 1), y)
        return self

    def __call__(self, raw: np.ndarray) -> np.ndarray:
        if self.method == "isotonic":
            return self.model.predict(raw)
        if self.method == "sigmoid":
            return self.model.predict_proba(_logit(raw).reshape(-1, 1))[:, 1]
        return raw


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def evaluate(y_true, proba: np.ndarray) -> dict:
    """Qualité du classement (AUC, top 10 %, top 20 %) et de la calibration des probabilités."""
    y_true = np.asarray(y_true)
    proba = np.asarray(proba, dtype=float)
    order = np.argsort(-proba, kind="stable")
    k10 = max(1, int(round(len(y_true) * 0.1)))
    taux = float(y_true.mean())
    curve = gain_curve(y_true, proba)
    deciles = calibration_table(y_true, proba)
    return {
        "auc_test": round(float(roc_auc_score(y_true, proba)), 4),
        "precision_moyenne_test": round(float(average_precision_score(y_true, proba)), 4),
        "precision_top10": round(float(y_true[order[:k10]].mean()), 4),
        "lift_top10": round(float(y_true[order[:k10]].mean() / taux), 2) if taux else None,
        "signatures_top20": round(next(p["pct_signatures"] for p in curve if abs(p["pct_appeles"] - 0.2) < 1e-9), 4),
        "taux_signature_reel": round(taux, 4),
        "probabilite_moyenne_predite": round(float(proba.mean()), 4),
        "ecart_calibration": round(float(sum(d["n"] * abs(d["predit"] - d["reel"]) for d in deciles) / len(y_true)), 4),
        "brier": round(float(brier_score_loss(y_true, proba)), 4),
        "courbe_gain": curve,
    }


def calibration_table(y: np.ndarray, p: np.ndarray, bins: int = 10) -> list[dict]:
    """Probabilité moyenne prédite vs taux réel, par décile de score."""
    df = pd.DataFrame({"y": y, "p": p})
    df["bin"] = pd.qcut(df["p"].rank(method="first"), min(bins, len(df)), labels=False)
    agg = df.groupby("bin").agg(predit=("p", "mean"), reel=("y", "mean"), n=("y", "size"))
    return [{k: round(float(v), 4) if k != "n" else int(v) for k, v in r.items()} for r in agg.to_dict("records")]


def split_data(X: pd.DataFrame, y: pd.Series, raw: pd.DataFrame, cfg: DatasetConfig):
    if cfg.split.method == "temporal":
        if cfg.split.order_by:
            order = pd.to_datetime(raw[cfg.split.order_by], errors="coerce", format="mixed")
            if order.isna().mean() > 0.5:   # pas une date : on essaie un ordre numérique
                order = pd.to_numeric(raw[cfg.split.order_by], errors="coerce")
            idx = order.sort_values(kind="stable").index
            X, y, raw = X.loc[idx], y.loc[idx], raw.loc[idx]
        cut = int(len(X) * (1 - cfg.split.test_size))
        return X.iloc[:cut], X.iloc[cut:], y.iloc[:cut], y.iloc[cut:], raw.iloc[:cut], raw.iloc[cut:]
    return train_test_split(X, y, raw, test_size=cfg.split.test_size, stratify=y, random_state=SEED)


def cv_splitter(cfg: DatasetConfig):
    if cfg.split.method == "temporal":
        return TimeSeriesSplit(n_splits=cfg.split.cv_folds)
    return StratifiedKFold(n_splits=cfg.split.cv_folds, shuffle=True, random_state=SEED)


def _oof_predictions(pipe: Pipeline, X: pd.DataFrame, y: pd.Series, cfg: DatasetConfig) -> tuple[np.ndarray, np.ndarray]:
    """Prédictions « hors échantillon » sur l'entraînement (pour l'AUC de validation et la calibration)."""
    cv = cv_splitter(cfg)
    if cfg.split.method == "temporal":
        pred = np.full(len(X), np.nan)
        for tr, va in cv.split(X):
            if y.iloc[tr].nunique() < 2:
                continue
            pred[va] = pipe.fit(X.iloc[tr], y.iloc[tr]).predict_proba(X.iloc[va])[:, 1]
        mask = ~np.isnan(pred)
        return pred[mask], mask
    pred = cross_val_predict(pipe, X, y, cv=cv, method="predict_proba", n_jobs=1)[:, 1]
    return pred, np.ones(len(X), dtype=bool)


def _fold_aucs(pred: np.ndarray, y: np.ndarray, X: pd.DataFrame, cfg: DatasetConfig, mask: np.ndarray) -> list[float]:
    aucs = []
    full = np.full(len(X), np.nan)
    full[mask] = pred
    for _, va in cv_splitter(cfg).split(X, y):
        yv, pv = y[va], full[va]
        ok = ~np.isnan(pv)
        if ok.sum() and len(np.unique(yv[ok])) == 2:
            aucs.append(roc_auc_score(yv[ok], pv[ok]))
    return aucs


def train(cfg: DatasetConfig, data: pd.DataFrame | None = None, source_override: str | None = None,
          log=print) -> ModelBundle:
    from .scoring import ModelBundle

    raw = data if data is not None else load_training_data(cfg, source_override)
    raw = raw.reset_index(drop=True)
    log(f"{len(raw):,} lignes".replace(",", " ") + f", {raw.shape[1]} colonnes chargées")
    y = make_target(raw, cfg.target.column, cfg.target.positive)
    schema = infer_schema(raw, cfg)
    for note in schema.notes:
        log(f"  • {note.replace('`', '')}")
    log(f"Variables : {len(schema.categorical)} catégorielles, {len(schema.numeric)} numériques")
    for col in leakage_suspects(raw, y, schema):
        note = (f"`{col}` prédit le résultat presque parfaitement à elle seule : est-elle connue AVANT le contact ? "
                "Sinon, l'ajouter à `exclude` (fuite de données).")
        schema.notes.append(note)
        log(f"  ⚠ {note.replace('`', '')}")
    X = prepare(raw, schema)
    X_train, X_test, y_train, y_test, raw_train, raw_test = split_data(X, y, raw, cfg)
    split_txt = "les plus récents" if cfg.split.method == "temporal" else "tirés au hasard"
    log(f"Test sur {len(X_test):,} prospects {split_txt}".replace(",", " ") + f", entraînement sur {len(X_train):,}".replace(",", " "))

    if cfg.split.method == "temporal":   # découpage au hasard gardé pour comparaison (plus optimiste)
        X_tr_r, X_te_r, y_tr_r, y_te_r = train_test_split(X, y, test_size=cfg.split.test_size, stratify=y,
                                                          random_state=SEED)

    results, fitted, oof = {}, {}, {}
    for kind in cfg.models:
        name = MODEL_NAMES[kind]
        pipe = build_pipeline(kind, schema)
        pred, mask = _oof_predictions(pipe, X_train, y_train, cfg)
        aucs = _fold_aucs(pred, y_train.values, X_train, cfg, mask)
        pipe.fit(X_train, y_train)
        res = {"auc_cv_moyenne": round(float(np.mean(aucs)), 4), "auc_cv_ecart_type": round(float(np.std(aucs)), 4),
               **evaluate(y_test.values, pipe.predict_proba(X_test)[:, 1])}
        extra = ""
        if cfg.split.method == "temporal":
            res["test_aleatoire"] = evaluate(y_te_r.values,
                                             clone(pipe).fit(X_tr_r, y_tr_r).predict_proba(X_te_r)[:, 1])
            extra = f" | test au hasard : AUC {res['test_aleatoire']['auc_test']:.3f}"
        results[name] = res
        fitted[kind], oof[kind] = pipe, (pred, y_train.values[mask])
        log(f"  {name:<22} AUC CV {np.mean(aucs):.3f} ± {np.std(aucs):.3f} | AUC test {res['auc_test']:.3f} | "
            f"top 10 % → {res['precision_top10']:.0%} de succès (×{res['lift_top10']}) | "
            f"top 20 % → {res['signatures_top20']:.0%} des succès{extra}")

    if cfg.deploy_model == "auto":
        best_kind = max(cfg.models, key=lambda k: results[MODEL_NAMES[k]]["auc_cv_moyenne"])
        why = "meilleure AUC en validation croisée"
    else:
        best_kind = cfg.deploy_model
        why = "imposé par la configuration (deploy_model)"
    best = MODEL_NAMES[best_kind]
    calibrator = Calibrator(cfg.calibration).fit(*oof[best_kind])
    if cfg.calibration != "none":
        test_cal = calibrator(fitted[best_kind].predict_proba(X_test)[:, 1])
        after = evaluate(y_test.values, test_cal)
        results[best]["calibration"] = {
            "methode": cfg.calibration,
            "brier_avant": results[best]["brier"], "brier_apres": after["brier"],
            "ecart_avant": results[best]["ecart_calibration"], "ecart_apres": after["ecart_calibration"],
            "par_decile": calibration_table(y_test.values, test_cal),
        }
        log(f"Calibration {cfg.calibration} : écart de calibration {results[best]['ecart_calibration']:.3f} → "
            f"{after['ecart_calibration']:.3f}")
    log(f"Modèle retenu : {best} ({why})")

    metrics = {
        "base": cfg.name,
        "modele_retenu": best,
        "taux_signature_global": round(float(y.mean()), 4),
        "nb_appels": int(len(y)),
        "nb_test": int(len(y_test)),
        "nb_entrainement": int(len(y_train)),
        "split": cfg.split.method,
        "validation": ("temporelle : entraînement sur les données les plus anciennes, test sur les "
                       f"{cfg.split.test_size:.0%} les plus récentes") if cfg.split.method == "temporal"
                      else f"au hasard : test sur {cfg.split.test_size:.0%} des données, stratifié",
        "score_probabilite": cfg.calibration != "none",
        "choix_modele": why,
        "modeles": results,
    }
    meta = {
        "base": cfg.name, "titre": cfg.display_title, "description": cfg.description,
        "entraine_le": datetime.now(UTC).isoformat(timespec="seconds"),
        "version_leadscoring": __version__, "python": platform.python_version(),
    }
    sample = raw_test.sample(min(500, len(raw_test)), random_state=SEED)
    keep = [c for c in raw.columns if c in schema.features or c == schema.id_column]
    sample = sample[keep].copy()
    if not schema.id_column:
        sample.insert(0, "id_prospect", [f"P{i:04d}" for i in range(1, len(sample) + 1)])
    return ModelBundle(schema=schema, pipeline=fitted[best_kind], calibrator=calibrator, model_kind=best_kind,
                       metrics=metrics, meta=meta, background=X_train.sample(min(1000, len(X_train)), random_state=SEED),
                       example=sample, reference=np.sort(fitted[best_kind].predict_proba(X_test)[:, 1]))


def save(bundle, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, out_dir / "model.joblib")
    (out_dir / "metrics.json").write_text(json.dumps(bundle.metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "schema.json").write_text(
        json.dumps({**bundle.meta, **bundle.schema.to_dict()}, indent=2, ensure_ascii=False, default=str),
        encoding="utf-8")
    bundle.example.to_csv(out_dir / "exemple_prospects.csv", index=False, sep=";")
