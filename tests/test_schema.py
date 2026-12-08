import numpy as np
import pandas as pd
import pytest

from leadscoring.config import ConfigError, from_dict
from leadscoring.schema import MISSING, OTHER, infer_schema, leakage_suspects, make_target, prepare


def test_inference_detects_types_id_and_dates(leads, config):
    s = infer_schema(leads, config)
    assert s.id_column == "ref_lead"
    assert "date" not in s.features                      # colonne d'ordre temporel, pas une variable
    assert set(s.categorical) == {"canal", "taille"}
    assert set(s.numeric) == {"visites", "jours_dernier_contact"}


def test_free_text_and_constant_columns_are_ignored(leads):
    df = leads.assign(note=[f"texte libre {i}" for i in range(len(leads))], pays="FR")
    s = infer_schema(df, from_dict({"name": "x", "target": {"column": "resultat", "positive": "oui"}}))
    assert "note" not in s.features and "pays" not in s.features
    assert any("pays" in n for n in s.notes)


def test_prepare_handles_sentinels_unknown_and_french_decimals(leads, config):
    s = infer_schema(leads, config)
    df = pd.DataFrame({"canal": ["web", "inconnu", None], "taille": ["PME", "PME", "GE"],
                       "visites": ["1,5", "x", 3], "jours_dernier_contact": [-1, 10, None]})
    X = prepare(df, s)
    assert X.loc[0, "visites"] == 1.5 and np.isnan(X.loc[1, "visites"])
    assert np.isnan(X.loc[0, "jours_dernier_contact"])     # -1 = jamais contacté → manquant
    assert X.loc[1, "canal"] in (OTHER, MISSING)           # catégorie jamais vue
    assert X.loc[2, "canal"] in (OTHER, MISSING)


def test_target_errors_are_explicit(leads):
    with pytest.raises(ConfigError, match="une seule classe"):
        make_target(leads, "resultat", ["peut-être"])
    with pytest.raises(ConfigError, match="n'existe pas"):
        make_target(leads, "absent", ["oui"])


def test_leakage_is_flagged(leads, config):
    y = make_target(leads, "resultat", ["oui"])
    df = leads.assign(montant_signe=np.where(y == 1, 100.0, np.nan))
    s = infer_schema(df, config)
    assert "montant_signe" in leakage_suspects(df, y, s)
