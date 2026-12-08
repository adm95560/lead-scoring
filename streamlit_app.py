"""Application web de lead scoring, pour n'importe quelle base entraînée.

Lancer en local : streamlit run streamlit_app.py
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from leadscoring.config import ROOT, ConfigError, from_dict
from leadscoring.data import read_bytes
from leadscoring.schema import MISSING, make_target
from leadscoring.scoring import LeadScorer, captured_share
from leadscoring.training import save, train

MODELS_DIR = Path(os.environ.get("LEADSCORING_MODELS_DIR", ROOT / "models"))
ALLOW_TRAINING = os.environ.get("LEADSCORING_ALLOW_TRAINING", "1") == "1"
COLORS = {"Fait monter le score": "#2E8B57", "Fait baisser le score": "#C0392B"}

st.set_page_config(page_title="Lead Scoring – Qui contacter en priorité ?", page_icon="📞", layout="wide")


@st.cache_resource
def get_scorer(name: str, mtime: float) -> LeadScorer:  # mtime : recharge si le modèle est réentraîné
    return LeadScorer(MODELS_DIR / name)


def list_models() -> dict[str, str]:
    out = {}
    for p in sorted(MODELS_DIR.glob("*/model.joblib")):
        meta_path = p.parent / "schema.json"
        title = json.loads(meta_path.read_text(encoding="utf-8")).get("titre") if meta_path.exists() else None
        out[p.parent.name] = title or p.parent.name
    return out


@st.cache_data(show_spinner=False)
def read_upload(data: bytes, name: str) -> pd.DataFrame:
    return read_bytes(data, name)


def fmt_int(n: int) -> str:
    return f"{n:,}".replace(",", " ")


# ---------- Barre latérale ----------
models = list_models()
with st.sidebar:
    st.header("1. Base / modèle")
    if not models:
        st.warning("Aucun modèle entraîné. Utilisez l'onglet « Ajouter une base » ou "
                   "`python -m leadscoring train --config configs/bank_marketing.yaml`.")
        model_name = None
    else:
        model_name = st.selectbox("Modèle", list(models), format_func=lambda k: models[k])

scorer = get_scorer(model_name, (MODELS_DIR / model_name / "model.joblib").stat().st_mtime) if model_name else None

st.title("📞 Lead Scoring : qui contacter en priorité ?")
st.markdown("Déposez une liste de prospects : l'outil les **classe**, donne à chacun un **niveau de priorité** "
            "et explique **pourquoi** il est bien ou mal noté. Il fonctionne avec n'importe quelle base "
            "historique décrite par un fichier de configuration.")

tab_score, tab_model, tab_new = st.tabs(["🎯 Scorer des prospects", "📊 Le modèle", "➕ Ajouter une base"])

# ---------- Onglet : scorer ----------
with tab_score:
    if scorer is None:
        st.info("Commencez par entraîner un modèle (onglet « Ajouter une base »).")
    else:
        schema, metrics = scorer.schema, scorer.bundle.metrics
        best = metrics["modeles"][metrics["modele_retenu"]]
        with st.sidebar:
            st.header("2. Vos prospects")
            source = st.radio("Source", ["Fichier d'exemple", "Importer un fichier"], label_visibility="collapsed")
            if source == "Importer un fichier":
                up = st.file_uploader("CSV, Excel, Parquet ou JSON", type=["csv", "txt", "xlsx", "xls", "parquet", "json"])
                prospects = read_upload(up.getvalue(), up.name) if up else None
            else:
                prospects = scorer.bundle.example.copy()
            st.download_button("Télécharger un fichier modèle", scorer.bundle.example.head(20)
                               .to_csv(index=False, sep=";").encode("utf-8-sig"), f"modele_{model_name}.csv")
            allow_missing = st.toggle("Accepter des colonnes absentes", value=False,
                                      help="Les colonnes absentes sont traitées comme non renseignées "
                                           "(au plus la moitié). Les scores sont alors moins fiables.")
            st.header("3. Capacité de l'équipe")
            capacite_pct = st.slider("Part des prospects que l'équipe peut contacter", 5, 100, 20, step=5,
                                     format="%d %%")

        if prospects is None:
            st.info("Importez un fichier dans la barre de gauche, ou utilisez le fichier d'exemple.")
            st.stop()

        # Correspondance manuelle des colonnes (quand les noms ne sont pas reconnus automatiquement).
        _, auto_report = scorer.check(prospects, None, True)
        expected = schema.features + ([schema.id_column] if schema.id_column else [])
        renamed_auto = set(auto_report.renamed.values())
        unresolved = [c for c in expected if c not in prospects.columns and c not in renamed_auto]
        mapping: dict[str, str] = {}
        with st.expander(f"🔗 Correspondance des colonnes ({len(unresolved)} à associer)", expanded=bool(unresolved)):
            if auto_report.renamed:
                st.caption("Reconnues automatiquement : " +
                           ", ".join(f"`{a}` → `{b}`" for a, b in auto_report.renamed.items()))
            free = ["(aucune)"] + [c for c in prospects.columns if c not in expected and c not in auto_report.renamed]
            for col in unresolved:
                choice = st.selectbox(f"{schema.label(col)} (`{col}`)", free, key=f"map_{model_name}_{col}")
                if choice != "(aucune)":
                    mapping[choice] = col
            if not unresolved:
                st.caption("Toutes les colonnes attendues sont présentes.")

        with st.spinner("Vérification et calcul des scores…"):
            res = scorer.score_frame(prospects, mapping, allow_missing)
        if res.report.errors:
            for issue in res.report.errors:
                st.error(issue.message)
            st.caption("Colonnes attendues : " + ", ".join(f"`{c}`" for c in schema.features))
            st.stop()
        warnings = [i for i in res.report.warnings if not i.message.startswith("La colonne « ")]
        if warnings:
            with st.expander(f"⚠️ {len(warnings)} point(s) d'attention sur le fichier"):
                for issue in warnings:
                    st.warning(issue.message)

        result, data, contrib = res.table, res.data, res.contributions
        n = len(result)
        k = max(1, int(round(n * capacite_pct / 100)))
        part = captured_share(best["courbe_gain"], k / n)
        st.subheader(f"Si l'équipe contacte {fmt_int(k)} prospects sur {fmt_int(n)}")
        c1, c2, c3 = st.columns(3)
        if scorer.shows_probability:
            attendu, hasard = result["score"].head(k).sum(), result["score"].mean() * k
            c1.metric("Succès attendus avec le score", f"{attendu:.0f}")
            c2.metric("Succès attendus au hasard", f"{hasard:.0f}")
            c3.metric("Gain", f"×{attendu / hasard:.1f}" if hasard else "–")
            st.caption("Estimations calculées à partir des probabilités calibrées du modèle.")
        else:
            c1.metric("Part des succès captés avec le score", f"{part:.0%}")
            c2.metric("Au hasard", f"{k / n:.0%}")
            c3.metric("Gain", f"×{part / (k / n):.1f}")
            st.caption("Estimation lue sur la courbe de gain mesurée sur la période de test. Le modèle classe "
                       "les prospects, mais ses probabilités ne sont pas calibrées pour cette base : on affiche donc "
                       "un rang et une priorité.")

        effet = scorer.context_effect(contrib)
        if schema.context and abs(effet) > 0.1:
            sens = "favorable" if effet > 0 else "défavorable"
            noms = ", ".join(schema.label(c).lower() for c in schema.context)
            st.info(f"**Contexte {sens}** pour ce fichier ({noms}). Il joue sur tous les prospects de la même façon : "
                    "il dit *quand* lancer la campagne, pas *qui* contacter. Il est donc retiré des raisons individuelles.")

        st.subheader("Liste priorisée")
        show = result.copy()
        show["a_contacter"] = show["rang"] <= k
        cols = ["rang", "a_contacter", "id_prospect"]
        cols += ["score"] if scorer.shows_probability else []
        cols += ["score_relatif", "priorite", "points_forts", "points_faibles"]
        st.dataframe(show[cols], hide_index=True, width="stretch", height=420, column_config={
            "rang": st.column_config.NumberColumn("Rang", width="small"),
            "a_contacter": st.column_config.CheckboxColumn("À contacter", width="small"),
            "id_prospect": "Prospect",
            "score": st.column_config.NumberColumn("Probabilité", format="percent"),
            "score_relatif": st.column_config.ProgressColumn(
                "Score relatif", format="%d", min_value=0, max_value=100,
                help="90 = mieux noté que 90 % des prospects de la période de test"),
            "priorite": "Priorité",
            "points_forts": st.column_config.TextColumn("Ce qui fait monter le score", width="large"),
            "points_faibles": st.column_config.TextColumn("Ce qui fait baisser le score", width="large"),
        })
        original = data.loc[result["_ligne"]].drop(columns=["id_prospect"], errors="ignore").reset_index(drop=True)
        export = pd.concat([result.drop(columns="_ligne"), original], axis=1)
        st.download_button("⬇️ Télécharger la liste priorisée (CSV)",
                           export.to_csv(index=False, sep=";").encode("utf-8-sig"),
                           f"prospects_priorises_{model_name}.csv", "text/csv")

        st.subheader("Zoom sur un prospect")
        choix = st.selectbox("Prospect", result.index, format_func=lambda i: (
            f"{result.loc[i, 'id_prospect']} – rang {result.loc[i, 'rang']} – {result.loc[i, 'priorite']}"))
        line = int(result.loc[choix, "_ligne"])
        row = data.loc[line]
        c = contrib.loc[line].drop(schema.context)
        detail = pd.DataFrame({"variable": [scorer.describe(f, row) for f in c.index], "effet": c.values})
        detail = detail.reindex(detail["effet"].abs().sort_values(ascending=False).index).head(8)
        detail["sens"] = np.where(detail["effet"] > 0, "Fait monter le score", "Fait baisser le score")
        left, right = st.columns([1, 3])
        with left:
            st.metric("Rang", f"{result.loc[choix, 'rang']} / {n}")
            if scorer.shows_probability:
                st.metric("Probabilité de succès", f"{result.loc[choix, 'score']:.0%}")
            st.markdown(f"**Priorité :** {result.loc[choix, 'priorite']}  \n"
                        f"**Score relatif :** {result.loc[choix, 'score_relatif']} / 100")
        with right:
            st.altair_chart(alt.Chart(detail).mark_bar().encode(
                x=alt.X("effet:Q", title=f"Effet sur le score ({scorer.unit})"),
                y=alt.Y("variable:N", sort=None, title=None, axis=alt.Axis(labelLimit=420, labelOverlap=False)),
                color=alt.Color("sens:N", scale=alt.Scale(domain=list(COLORS), range=list(COLORS.values())),
                                legend=alt.Legend(title=None, orient="bottom")),
                tooltip=["variable", alt.Tooltip("effet:Q", format=".3f")],
            ).properties(height=300), width="stretch")
        with st.expander("Toutes les informations du prospect"):
            st.dataframe(pd.DataFrame({"Information": [schema.label(f) for f in schema.features],
                                       "Valeur": [scorer.describe(f, row).split(" : ", 1)[-1] for f in schema.features]}),
                         hide_index=True, width="stretch")

# ---------- Onglet : le modèle ----------
with tab_model:
    if scorer is None:
        st.info("Aucun modèle.")
    else:
        schema, metrics, meta = scorer.schema, scorer.bundle.metrics, scorer.bundle.meta
        best = metrics["modeles"][metrics["modele_retenu"]]
        st.markdown(f"### {meta.get('titre', model_name)}")
        if meta.get("description"):
            st.markdown(meta["description"])
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Succès captés avec 20 % des contacts", f"{best['signatures_top20']:.0%}",
                  f"×{best['signatures_top20'] / 0.2:.1f} vs hasard")
        k2.metric("AUC (test)", f"{best['auc_test']:.2f}")
        k3.metric("Taux de succès moyen", f"{metrics['taux_signature_global']:.1%}")
        k4.metric("Lignes d'historique", fmt_int(metrics["nb_appels"]))
        st.caption(f"Modèle : **{metrics['modele_retenu']}** ({metrics.get('choix_modele', '')}). "
                   f"Validation {metrics.get('validation', '')}. Entraîné le {meta.get('entraine_le', '?')[:10]}.")

        g = pd.DataFrame(best["courbe_gain"]).assign(modele=lambda d: d["pct_signatures"], hasard=lambda d: d["pct_appeles"])
        g = g.melt("pct_appeles", ["modele", "hasard"], var_name="strategie", value_name="succes")
        g["strategie"] = g["strategie"].map({"modele": "Avec le score", "hasard": "Au hasard"})
        st.altair_chart(alt.Chart(g).mark_line(point=True).encode(
            x=alt.X("pct_appeles:Q", axis=alt.Axis(format="%"), title="Part des prospects contactés"),
            y=alt.Y("succes:Q", axis=alt.Axis(format="%"), title="Part des succès obtenus"),
            color=alt.Color("strategie:N", title=None,
                            scale=alt.Scale(domain=["Avec le score", "Au hasard"], range=["#2E6DB4", "#9CA3AF"])),
        ).properties(height=320, title="Courbe de gain (jeu de test)"), width="stretch")

        st.markdown("#### Comparaison des modèles")
        rows = {}
        for name, r in metrics["modeles"].items():
            rows[name] = {"AUC validation croisée": r["auc_cv_moyenne"], "AUC test": r["auc_test"],
                          "Succès (top 20 %)": r["signatures_top20"], "Précision top 10 %": r.get("precision_top10")}
            if "test_aleatoire" in r:
                rows[name]["AUC test au hasard"] = r["test_aleatoire"]["auc_test"]
        st.dataframe(pd.DataFrame(rows).T.style.format("{:.3f}", na_rep="–"), width="stretch")
        if "calibration" in best:
            cal = best["calibration"]
            st.caption(f"Calibration {cal['methode']} : écart moyen entre probabilité prédite et taux réel "
                       f"{cal['ecart_avant']:.3f} → {cal['ecart_apres']:.3f}.")

        st.markdown("#### Colonnes attendues dans un fichier de prospects")
        st.dataframe(pd.DataFrame([{
            "Colonne": c, "Libellé": schema.label(c), "Type": "catégorie" if c in schema.categorical else "nombre",
            "Valeurs connues / plage": (", ".join(v for v in schema.categories[c] if v != MISSING)[:120]
                                        if c in schema.categorical else
                                        (f"{schema.numeric_ranges[c]['min']:g} à {schema.numeric_ranges[c]['max']:g}"
                                         if schema.numeric_ranges.get(c) else "")),
            "Autres noms acceptés": ", ".join(schema.aliases.get(c, [])),
        } for c in schema.features]), hide_index=True, width="stretch")
        if schema.notes:
            with st.expander("Décisions prises automatiquement à l'entraînement"):
                for note in schema.notes:
                    st.markdown(f"- {note}")

# ---------- Onglet : ajouter une base ----------
with tab_new:
    st.markdown("Entraînez un modèle sur **votre propre historique** : un fichier où chaque ligne est un prospect "
                "déjà contacté, avec une colonne qui dit s'il a signé / converti.")
    if not ALLOW_TRAINING:
        st.info("L'entraînement depuis l'interface est désactivé sur ce déploiement (LEADSCORING_ALLOW_TRAINING=0). "
                "Utilisez `python -m leadscoring train --config ...`.")
    else:
        hist = st.file_uploader("Historique (CSV, Excel, Parquet, JSON)", type=["csv", "txt", "xlsx", "xls", "parquet", "json"],
                                key="hist")
        if hist:
            df = read_upload(hist.getvalue(), hist.name)
            st.caption(f"{fmt_int(len(df))} lignes, {df.shape[1]} colonnes")
            st.dataframe(df.head(5), width="stretch")
            c1, c2 = st.columns(2)
            target = c1.selectbox("Colonne résultat (cible)", df.columns,
                                  index=max(0, len(df.columns) - 1))
            values = [str(v) for v in df[target].dropna().unique()[:50]]
            positive = c2.multiselect("Valeur(s) qui comptent comme un succès", values,
                                      default=[v for v in values if v.lower() in ("1", "yes", "oui", "true", "gagné", "won")])
            exclude = st.multiselect("Colonnes à exclure (connues seulement après le contact, identifiants…)",
                                     [c for c in df.columns if c != target])
            c3, c4, c5 = st.columns(3)
            name = c3.text_input("Nom court de la base", value=Path(hist.name).stem.lower().replace(" ", "_")[:40])
            split = c4.selectbox("Validation", ["random", "temporal"],
                                 format_func=lambda s: {"random": "Au hasard", "temporal": "Temporelle (plus réaliste)"}[s])
            order_by = c5.selectbox("Colonne de date (validation temporelle)", ["(ordre des lignes)"] + list(df.columns),
                                    disabled=split != "temporal")
            calibration = st.selectbox("Probabilités", ["isotonic", "none"], format_func=lambda s: {
                "isotonic": "Calibrer (le taux de succès est stable dans le temps)",
                "none": "Ne pas calibrer : afficher seulement un rang"}[s])
            if st.button("Entraîner le modèle", type="primary", disabled=not positive or not name):
                cfg_dict = {"name": name, "title": name.replace("_", " ").capitalize(),
                            "target": {"column": target, "positive": positive}, "exclude": exclude,
                            "split": {"method": split, "order_by": None if order_by.startswith("(") else order_by},
                            "calibration": calibration}
                try:
                    cfg = from_dict(cfg_dict)
                    make_target(df, target, positive)
                    logs = st.empty()
                    lines: list[str] = []

                    def log(msg: str) -> None:
                        lines.append(msg)
                        logs.code("\n".join(lines))

                    with st.spinner("Entraînement en cours (quelques dizaines de secondes)…"):
                        bundle = train(cfg, data=df, log=log)
                        save(bundle, MODELS_DIR / name)
                    import yaml
                    st.success(f"Modèle « {name} » entraîné. Choisissez-le dans la barre latérale pour scorer des prospects.")
                    st.download_button("Télécharger la configuration (YAML)",
                                       yaml.safe_dump(cfg_dict, allow_unicode=True, sort_keys=False),
                                       f"{name}.yaml")
                    st.cache_resource.clear()
                except (ConfigError, ValueError) as e:
                    st.error(str(e))

st.divider()
st.caption("Projet réalisé par **Adam Amrani** · [GitHub](https://github.com/adm95560) · "
           "[LinkedIn](https://www.linkedin.com/in/adam-amrani)")
