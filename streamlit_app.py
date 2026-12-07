"""Application web de lead scoring.

Lancer en local : streamlit run streamlit_app.py
"""
import io
import json
import sys
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from features import INPUT_COLUMNS, LABELS  # noqa: E402
from scoring import MACRO, LeadScorer  # noqa: E402

st.set_page_config(page_title="Lead Scoring – Qui appeler en priorité ?", page_icon="📞", layout="wide")


@st.cache_resource
def get_scorer() -> LeadScorer:
    return LeadScorer()


@st.cache_data
def get_metrics() -> dict:
    return json.loads((ROOT / "models" / "metrics.json").read_text())


def read_upload(data: bytes) -> pd.DataFrame:
    text = data.decode("utf-8-sig")
    sep = ";" if text.splitlines()[0].count(";") >= text.splitlines()[0].count(",") else ","
    return pd.read_csv(io.StringIO(text), sep=sep)


def priority(score: float) -> str:
    if score >= 0.5:
        return "🔴 Haute"
    if score >= 0.2:
        return "🟠 Moyenne"
    return "⚪ Basse"


scorer = get_scorer()
metrics = get_metrics()
best = metrics["modeles"][metrics["modele_retenu"]]

# ---------- En-tête ----------
st.title("📞 Lead Scoring : qui appeler en priorité ?")
st.markdown(
    "Déposez votre liste de prospects : l'outil donne à chacun **une probabilité de signer**, "
    "trie la liste et explique **pourquoi** chaque prospect est bien ou mal noté."
)
k1, k2, k3 = st.columns(3)
k1.metric("Signatures captées avec 20 % des appels", f"{best['signatures_top20']:.0%}",
          f"×{best['signatures_top20'] / 0.2:.1f} par rapport au hasard")
k2.metric("AUC du modèle (jeu de test)", f"{best['auc_test']:.2f}")
k3.metric("Appels utilisés pour l'entraînement", f"{metrics['nb_appels']:,}".replace(",", " "))

tab_score, tab_how = st.tabs(["🎯 Scorer mes prospects", "ℹ️ Comment ça marche"])

# ---------- Barre latérale ----------
with st.sidebar:
    st.header("1. Vos prospects")
    source = st.radio("Source", ["Fichier d'exemple (500 prospects)", "Importer mon fichier CSV"])
    if source.startswith("Importer"):
        upload = st.file_uploader("Fichier CSV (séparateur ; ou ,)", type="csv")
        st.caption("Colonnes attendues : " + ", ".join(f"`{c}`" for c in INPUT_COLUMNS)
                   + ". Une colonne `id_prospect` est conseillée.")
        st.download_button("Télécharger le modèle de fichier",
                           (ROOT / "data" / "exemple_prospects.csv").read_bytes(),
                           "exemple_prospects.csv", "text/csv")
        prospects = read_upload(upload.getvalue()) if upload else None
    else:
        prospects = pd.read_csv(ROOT / "data" / "exemple_prospects.csv", sep=";")

    st.header("2. Capacité de l'équipe")
    capacite_pct = st.slider("Part des prospects que l'équipe peut appeler", 5, 100, 20, step=5, format="%d %%")

# ---------- Onglet scoring ----------
with tab_score:
    if prospects is None:
        st.info("Importez un fichier CSV dans la barre de gauche, ou utilisez le fichier d'exemple.")
        st.stop()
    missing = [c for c in INPUT_COLUMNS if c not in prospects.columns]
    if missing:
        st.error("Il manque des colonnes dans votre fichier : " + ", ".join(f"`{c}`" for c in missing))
        st.stop()

    prospects = prospects.reset_index(drop=True)
    if "id_prospect" not in prospects.columns:
        prospects.insert(0, "id_prospect", [f"P{i:04d}" for i in range(1, len(prospects) + 1)])

    with st.spinner("Calcul des scores…"):
        scores = scorer.score(prospects)
        reasons = scorer.reasons(prospects)
        contrib = scorer.contributions(prospects)

    result = pd.DataFrame({
        "id_prospect": prospects["id_prospect"],
        "score": scores,
        "priorite": [priority(s) for s in scores],
        "points_forts": reasons["points_forts"],
        "points_faibles": reasons["points_faibles"],
    }).sort_values("score", ascending=False).reset_index(drop=True)
    result.insert(0, "rang", range(1, len(result) + 1))

    n = len(result)
    k = max(1, int(round(n * capacite_pct / 100)))
    attendu_score = result["score"].head(k).sum()
    attendu_hasard = result["score"].mean() * k

    st.subheader(f"Si l'équipe appelle {k} prospects sur {n}")
    c1, c2, c3 = st.columns(3)
    c1.metric("Signatures attendues avec le score", f"{attendu_score:.0f}")
    c2.metric("Signatures attendues au hasard", f"{attendu_hasard:.0f}")
    c3.metric("Gain", f"+{attendu_score - attendu_hasard:.0f} signatures",
              f"×{attendu_score / attendu_hasard:.1f}" if attendu_hasard > 0 else None)
    st.caption("Estimations calculées à partir des probabilités du modèle.")

    effet = scorer.context_effect(prospects)
    if abs(effet) > 0.1:
        sens = "favorable" if effet > 0 else "défavorable"
        st.info(f"**Contexte économique {sens}** pour cette campagne (emploi, taux d'intérêt, confiance des ménages). "
                "Il joue sur tous les prospects de la même façon : il dit *quand* lancer la campagne, "
                "pas *qui* appeler. Il n'apparaît donc pas dans les raisons individuelles ci-dessous.")

    st.subheader("Liste d'appels priorisée")
    show = result.copy()
    show["a_appeler"] = show["rang"] <= k
    st.dataframe(
        show[["rang", "a_appeler", "id_prospect", "score", "priorite", "points_forts", "points_faibles"]],
        hide_index=True, width="stretch", height=420,
        column_config={
            "rang": st.column_config.NumberColumn("Rang", width="small"),
            "a_appeler": st.column_config.CheckboxColumn("À appeler", width="small"),
            "id_prospect": "Prospect",
            "score": st.column_config.ProgressColumn("Probabilité de signer", format="percent", min_value=0, max_value=1),
            "priorite": "Priorité",
            "points_forts": st.column_config.TextColumn("Ce qui fait monter le score", width="large"),
            "points_faibles": st.column_config.TextColumn("Ce qui fait baisser le score", width="large"),
        },
    )
    export = result.merge(prospects, on="id_prospect")
    st.download_button("⬇️ Télécharger la liste priorisée (CSV)",
                       export.to_csv(index=False, sep=";").encode("utf-8-sig"),
                       "prospects_priorises.csv", "text/csv")

    st.subheader("Zoom sur un prospect")
    choix = st.selectbox("Prospect", result["id_prospect"], format_func=lambda i: (
        f"{i} – {result.loc[result['id_prospect'] == i, 'score'].iloc[0]:.0%}"))
    idx = prospects.index[prospects["id_prospect"] == choix][0]
    row = prospects.loc[idx]
    c = contrib.loc[idx].copy()
    c["deja_contacte"] += c.pop("jours_depuis_contact")
    c = c.drop(MACRO)
    detail = pd.DataFrame({
        "variable": [scorer.describe(f, row) for f in c.index],
        "effet": c.values,
    })
    detail = detail.reindex(detail["effet"].abs().sort_values(ascending=False).index).head(8)
    detail["sens"] = np.where(detail["effet"] > 0, "Fait monter le score", "Fait baisser le score")

    left, right = st.columns([1, 3])
    with left:
        st.metric("Probabilité de signer", f"{scores[idx]:.0%}")
        st.markdown(f"**Priorité :** {priority(scores[idx])}")
        st.markdown(
            f"**Profil :** {row['age']} ans, {LABELS['job'].lower()} : {scorer.describe('job', row).split(' : ')[1]}  \n"
            f"**Campagne précédente :** {scorer.describe('poutcome', row).split(' : ')[1]}  \n"
            f"**Appels déjà passés dans cette campagne :** {row['campaign']}"
        )
    with right:
        chart = alt.Chart(detail).mark_bar().encode(
            x=alt.X("effet:Q", title="Effet sur le score"),
            y=alt.Y("variable:N", sort=None, title=None, axis=alt.Axis(labelLimit=420, labelOverlap=False)),
            color=alt.Color("sens:N", scale=alt.Scale(domain=["Fait monter le score", "Fait baisser le score"],
                                                     range=["#2E8B57", "#C0392B"]), legend=alt.Legend(title=None, orient="bottom")),
            tooltip=["variable", alt.Tooltip("effet:Q", format=".2f")],
        ).properties(height=300)
        st.altair_chart(chart, width="stretch")

# ---------- Onglet explications ----------
with tab_how:
    nb_appels = f"{metrics['nb_appels']:,}".replace(",", " ")
    st.markdown(f"""
### Le problème
Dans une campagne de prospection téléphonique, seulement **{metrics['taux_signature_global']:.0%}** des prospects signent.
Appeler tout le monde coûte du temps et de l'argent.

### La solution
Un modèle de Machine Learning (**{metrics['modele_retenu']}**) entraîné sur {nb_appels} appels réels
d'une banque (jeu *Bank Marketing*, UCI) estime la probabilité que chaque prospect signe, **avant de l'appeler**.
Il utilise le profil du prospect, l'historique de contact et le contexte économique.
La durée de l'appel n'est volontairement pas utilisée : on ne la connaît qu'après l'appel.

### Le résultat
""")
    g = pd.DataFrame(best["courbe_gain"]).assign(
        modele=lambda d: d["pct_signatures"], hasard=lambda d: d["pct_appeles"])
    g = g.melt("pct_appeles", ["modele", "hasard"], var_name="strategie", value_name="signatures")
    g["strategie"] = g["strategie"].map({"modele": "Avec le score", "hasard": "Au hasard"})
    st.altair_chart(alt.Chart(g).mark_line(point=True).encode(
        x=alt.X("pct_appeles:Q", axis=alt.Axis(format="%"), title="Part des prospects appelés"),
        y=alt.Y("signatures:Q", axis=alt.Axis(format="%"), title="Part des signatures obtenues"),
        color=alt.Color("strategie:N", title=None, scale=alt.Scale(domain=["Avec le score", "Au hasard"], range=["#2E6DB4", "#9CA3AF"])),
    ).properties(height=350), width="stretch")
    st.markdown(f"""
En appelant les **20 %** de prospects les mieux notés, l'équipe obtient **{best['signatures_top20']:.0%}** des signatures.

### Comparaison des modèles
""")
    comp = pd.DataFrame({n: {"AUC validation croisée": r["auc_cv_moyenne"], "AUC test": r["auc_test"],
                             "Signatures (top 20 %)": r["signatures_top20"]}
                         for n, r in metrics["modeles"].items()}).T
    st.dataframe(comp.style.format({"AUC validation croisée": "{:.3f}", "AUC test": "{:.3f}",
                                    "Signatures (top 20 %)": "{:.0%}"}), width="stretch")
    st.markdown("""
### Les explications
Chaque score est expliqué avec **SHAP** : pour chaque prospect, on calcule combien chaque information
(âge, canal, historique…) a fait monter ou baisser sa probabilité. Un commercial sait ainsi pourquoi il appelle.

### Limites
Les données datent de 2008 – 2010 et viennent d'une seule banque. En entreprise, le modèle serait réentraîné
sur l'historique de l'équipe commerciale.

---
Projet réalisé par **Adam Amrani** · [GitHub](https://github.com/adm95560) · [LinkedIn](https://www.linkedin.com/in/adam-amrani)
""")
