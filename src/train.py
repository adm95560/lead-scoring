"""Entraîne et compare les modèles, puis sauvegarde le meilleur.

Usage : python src/train.py
Produit :
  models/model.joblib          le pipeline complet (préparation + modèle)
  models/metrics.json          les scores de chaque modèle et la courbe de gain
  data/exemple_prospects.csv   500 prospects jamais vus par le modèle, pour tester l'application
"""
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent))
from features import CATEGORICAL, INPUT_COLUMNS, NUMERIC, ROOT, load_raw, prepare, target  # noqa: E402

SEED = 42


def build_models() -> dict:
    def onehot():
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)

    return {
        "Régression logistique": Pipeline([
            ("prep", ColumnTransformer([("cat", onehot(), CATEGORICAL), ("num", StandardScaler(), NUMERIC)])),
            ("model", LogisticRegression(max_iter=2000)),
        ]),
        "Random Forest": Pipeline([
            ("prep", ColumnTransformer([("cat", onehot(), CATEGORICAL), ("num", "passthrough", NUMERIC)])),
            ("model", RandomForestClassifier(n_estimators=400, min_samples_leaf=20, n_jobs=-1, random_state=SEED)),
        ]),
        "XGBoost": Pipeline([
            ("prep", ColumnTransformer([("cat", onehot(), CATEGORICAL), ("num", "passthrough", NUMERIC)])),
            ("model", XGBClassifier(
                n_estimators=400, learning_rate=0.03, max_depth=4, subsample=0.8,
                colsample_bytree=0.8, eval_metric="logloss", random_state=SEED,
            )),
        ]),
    }


def gain_curve(y_true: np.ndarray, scores: np.ndarray, steps: int = 20) -> list[dict]:
    """Part des signatures obtenues en appelant les X % de prospects les mieux notés."""
    order = np.argsort(-scores)
    y_sorted = y_true[order]
    total = y_sorted.sum()
    points = [{"pct_appeles": 0.0, "pct_signatures": 0.0}]
    for i in range(1, steps + 1):
        k = int(round(len(y_sorted) * i / steps))
        points.append({"pct_appeles": i / steps, "pct_signatures": float(y_sorted[:k].sum() / total)})
    return points


def main() -> None:
    raw = load_raw()
    X, y = prepare(raw), target(raw)
    X_train, X_test, y_train, y_test, raw_train, raw_test = train_test_split(
        X, y, raw, test_size=0.2, stratify=y, random_state=SEED
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    results = {}
    fitted = {}
    for name, model in build_models().items():
        cv_auc = cross_val_score(model, X_train, y_train, cv=cv, scoring="roc_auc", n_jobs=1)
        model.fit(X_train, y_train)
        proba = model.predict_proba(X_test)[:, 1]
        curve = gain_curve(y_test.values, proba)
        top20 = next(p["pct_signatures"] for p in curve if abs(p["pct_appeles"] - 0.2) < 1e-9)
        results[name] = {
            "auc_cv_moyenne": round(float(cv_auc.mean()), 4),
            "auc_cv_ecart_type": round(float(cv_auc.std()), 4),
            "auc_test": round(float(roc_auc_score(y_test, proba)), 4),
            "precision_moyenne_test": round(float(average_precision_score(y_test, proba)), 4),
            "signatures_top20": round(top20, 4),
            "courbe_gain": curve,
        }
        fitted[name] = model
        print(f"{name:<22} AUC CV {cv_auc.mean():.3f} ± {cv_auc.std():.3f} | AUC test "
              f"{results[name]['auc_test']:.3f} | top 20 % → {top20:.1%} des signatures")

    best = max(results, key=lambda n: results[n]["auc_cv_moyenne"])
    print(f"\nModèle retenu : {best}")

    (ROOT / "models").mkdir(exist_ok=True)
    joblib.dump(fitted[best], ROOT / "models" / "model.joblib")
    meta = {
        "modele_retenu": best,
        "taux_signature_global": round(float(y.mean()), 4),
        "nb_appels": int(len(y)),
        "nb_test": int(len(y_test)),
        "modeles": results,
    }
    (ROOT / "models" / "metrics.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))

    # Fichier d'exemple pour l'application : des prospects du jeu de test (jamais vus à l'entraînement),
    # sans la réponse ni la durée d'appel.
    sample = raw_test.sample(500, random_state=SEED)[INPUT_COLUMNS].copy()
    sample.insert(0, "id_prospect", [f"P{i:04d}" for i in range(1, len(sample) + 1)])
    sample.to_csv(ROOT / "data" / "exemple_prospects.csv", index=False, sep=";")


if __name__ == "__main__":
    main()
