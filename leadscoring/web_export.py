"""Export d'un modèle XGBoost pour le site statique (docs/) : le score et les explications SHAP y sont
recalculés dans le navigateur par docs/scorer.js, sans serveur."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .scoring import ModelBundle


def _trees(booster) -> list[dict]:
    trees = []
    for dump in booster.get_dump(dump_format="json", with_stats=True):
        nodes, stack = {}, [json.loads(dump)]
        while stack:
            node = stack.pop()
            nodes[node["nodeid"]] = node
            stack += node.get("children", [])
        size = max(nodes) + 1
        t = {k: [0] * size for k in "ftyncvm"}
        for i, node in nodes.items():
            t["c"][i] = node["cover"]
            if "leaf" in node:
                t["f"][i], t["v"][i] = -1, node["leaf"]
            else:
                t["f"][i] = int(node["split"].lstrip("f"))
                t["t"][i], t["y"][i], t["n"][i] = node["split_condition"], node["yes"], node["no"]
                t["m"][i] = node.get("missing", node["no"])   # branche suivie si la valeur manque
        trees.append(t)
    return trees


def export(bundle: ModelBundle, out_dir: Path) -> Path:
    if bundle.model_kind != "xgboost":
        raise ValueError("Le site statique ne sait recalculer que des modèles XGBoost "
                         "(mettre `deploy_model: xgboost` dans la configuration).")
    s = bundle.schema
    booster = bundle.pipeline.named_steps["model"].get_booster()
    base = json.loads(booster.save_config())["learner"]["learner_model_param"]["base_score"]
    ref = bundle.reference
    # 1 000 quantiles suffisent pour situer un prospect parmi ceux de la période de test.
    quantiles = np.quantile(ref, np.linspace(0, 1, 1001)).round(6).tolist() if len(ref) else []
    model = {
        "base_score": float(str(base).strip("[]")),
        "categorical": s.categorical,
        "numeric": s.numeric,
        "categories": s.categories,
        "sentinels": s.sentinels,
        "context": s.context,
        "labels": {c: s.label(c) for c in s.features},
        "value_labels": s.value_labels,
        "input_columns": s.features,
        "id_column": s.id_column,
        "reference": quantiles,
        "trees": _trees(booster),
        "metrics": bundle.metrics,
        "meta": bundle.meta,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "model.json"
    path.write_text(json.dumps(model, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    bundle.example.to_csv(out_dir / "exemple_prospects.csv", index=False, sep=";")
    return path
