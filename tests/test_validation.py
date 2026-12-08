import pandas as pd

from leadscoring.schema import infer_schema
from leadscoring.validation import map_columns, normalize, validate


def schema(leads, config):
    return infer_schema(leads, config)


def test_normalize():
    assert normalize("Âge Client") == normalize("age_client") == "ageclient"


def test_columns_are_matched_by_case_accents_and_aliases(leads, config):
    s = schema(leads, config)
    df = leads.rename(columns={"canal": "SOURCE", "visites": "Visites", "taille": "Taille "})
    out, renamed = map_columns(df, s)
    assert renamed == {"SOURCE": "canal", "Visites": "visites", "Taille ": "taille"}
    assert set(s.features) <= set(out.columns)


def test_manual_mapping_wins(leads, config):
    s = schema(leads, config)
    df = leads.rename(columns={"canal": "origine_du_lead"})
    _, report = validate(df, s, mapping={"origine_du_lead": "canal"})
    assert report.ok and report.renamed["origine_du_lead"] == "canal"


def test_missing_columns(leads, config):
    s = schema(leads, config)
    df = leads.drop(columns=["visites"])
    assert not validate(df, s)[1].ok
    _, report = validate(df, s, allow_missing_columns=True)
    assert report.ok and any("absentes" in w.message for w in report.warnings)
    assert not validate(df.drop(columns=["canal", "taille", "jours_dernier_contact"]), s,
                        allow_missing_columns=True)[1].ok   # plus de la moitié manque


def test_unknown_categories_and_bad_numbers_are_reported(leads, config):
    s = schema(leads, config)
    df = leads.head(100).copy()
    df["visites"] = df["visites"].astype(object)
    df.loc[:4, "visites"] = "beaucoup"
    df.loc[:2, "canal"] = "radio"
    _, report = validate(df, s)
    msgs = " ".join(i.message for i in report.warnings)
    assert report.ok and "radio" in msgs and "beaucoup" in msgs
    df["canal"] = "radio"                                  # tout est inconnu : mauvais fichier ?
    assert not validate(df, s)[1].ok


def test_empty_file_is_rejected(leads, config):
    assert not validate(pd.DataFrame(columns=leads.columns), schema(leads, config))[1].ok
