import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from leadscoring.scoring import LeadScorer
from leadscoring.web_export import export

ROOT = Path(__file__).resolve().parents[1]
JS = """
const Scorer = require(process.argv[2]);
const fs = require("fs");
const sc = new Scorer(JSON.parse(fs.readFileSync(process.argv[3])));
const rows = JSON.parse(fs.readFileSync(process.argv[4]));
console.log(JSON.stringify(rows.map(r => { const o = sc.run(r); return [o.score, o.contrib, sc.percentile(o.score)]; })));
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js absent")
def test_javascript_scorer_matches_python(bundle, leads, tmp_path):
    export(bundle, tmp_path)
    rows = leads.drop(columns="resultat").head(100).copy()
    rows.loc[:9, "visites"] = None                         # valeurs manquantes
    rows.loc[10:14, "canal"] = "jamais_vu"                 # catégorie inconnue
    rows.astype(object).where(rows.notna(), None).to_json(tmp_path / "rows.json", orient="records")
    (tmp_path / "run.js").write_text(JS)
    out = subprocess.run(["node", str(tmp_path / "run.js"), str(ROOT / "docs" / "scorer.js"),
                          str(tmp_path / "model.json"), str(tmp_path / "rows.json")],
                         capture_output=True, text=True, check=True)
    js = json.loads(out.stdout)
    scorer = LeadScorer(bundle)
    py = scorer.raw_score(rows)
    contrib = scorer.contributions(rows)
    assert np.abs(py - np.array([r[0] for r in js])).max() < 1e-5
    js_contrib = pd.DataFrame([r[1] for r in js])[contrib.columns].values
    assert np.abs(contrib.values - js_contrib).max() < 1e-4
