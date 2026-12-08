# 📞 Lead Scoring : qui contacter en priorité ?

[![CI](https://github.com/adm95560/lead-scoring/actions/workflows/ci.yml/badge.svg)](https://github.com/adm95560/lead-scoring/actions/workflows/ci.yml)

> Un outil qui **classe des prospects**, donne à chacun un **niveau de priorité** et explique **pourquoi** il est bien ou mal noté. Il marche avec **n'importe quelle base de prospects** : un fichier CSV/Excel/Parquet ou une table SQL, décrits par un petit fichier de configuration.

**🔗 Démo en ligne : https://adm95560.github.io/lead-scoring/** (à vérifier après l'activation de GitHub Pages)

![Courbe de gain](reports/figures/courbe_gain.png)

## En bref

| | |
|---|---|
| **Entrée** | Un historique de prospects déjà contactés, avec une colonne résultat (signé, converti, gagné…) |
| **Sortie** | Une liste triée : rang, priorité (haute / moyenne / basse), score relatif, raisons du score (SHAP) |
| **Bases fournies** | [Bank Marketing (UCI)](configs/bank_marketing.yaml), 41 188 appels réels · [Leads B2B (démo fictive)](configs/demo_b2b.yaml), 8 000 leads aux colonnes totalement différentes |
| **Utilisation** | Application web (Streamlit), API REST (FastAPI), ligne de commande, site statique |
| **Déploiement** | `docker compose up` : application et API en une commande |

## Démarrage rapide

```bash
pip install -r requirements.txt
streamlit run streamlit_app.py        # application : http://localhost:8501
```

Ou avec Docker, sans rien installer d'autre :

```bash
docker compose up --build             # application : http://localhost:8501 · API : http://localhost:8000/docs
```

Les modèles des deux bases fournies sont déjà entraînés dans `models/`.

## Brancher sa propre base

Trois commandes, à partir d'un historique où chaque ligne est un prospect déjà contacté :

```bash
# 1. Générer un brouillon de configuration (types de colonnes, identifiant, fuites de données détectés)
python -m leadscoring init --data mes_leads.xlsx --target Statut --positive Gagné --name mes_leads

# 2. Relire configs/mes_leads.yaml, puis entraîner
python -m leadscoring train --config configs/mes_leads.yaml
#    (ou directement depuis la base : --data env:CRM_URL --table leads)

# 3. Scorer un nouveau fichier de prospects
python -m leadscoring score --model mes_leads --input nouveaux_prospects.csv
```

C'est aussi possible **sans ligne de commande**, depuis l'onglet « Ajouter une base » de l'application.

### Ce que l'outil gère tout seul

- **Formats** : CSV (séparateur `;` `,` tabulation détecté, décimales à la française), CSV compressé, Excel, Parquet, JSON, ou une table / requête SQL (PostgreSQL, MySQL, SQLite… via SQLAlchemy).
- **Types de colonnes** détectés automatiquement ; identifiants, dates, texte libre et colonnes constantes écartés, avec une note qui l'explique.
- **Fuites de données** : une colonne qui prédit le résultat presque parfaitement à elle seule (ex. « montant signé ») est signalée, et exclue du brouillon de configuration.
- **Noms de colonnes différents** au moment du scoring : `Âge Client`, `age_client` et `AGE CLIENT` sont reconnus comme la même colonne ; des alias se déclarent dans la config, et l'application propose une correspondance manuelle.
- **Fichiers imparfaits** : rien n'est ignoré en silence. Colonnes manquantes, valeurs non numériques, catégories jamais vues, valeurs hors de la plage d'entraînement, identifiants en double : chaque problème remonte avec un message clair. Une erreur bloque (ex. colonnes manquantes), un avertissement non.
- **Valeurs « codes »** comme `pdays = 999` (jamais contacté) : déclarées comme sentinelles, elles deviennent des valeurs manquantes pour le modèle et une phrase lisible dans les explications.

### Le fichier de configuration

Seuls `name` et `target` sont obligatoires ; tout le reste a une valeur par défaut. Exemple commenté : [`configs/demo_b2b.yaml`](configs/demo_b2b.yaml).

| Clé | Rôle | Défaut |
|---|---|---|
| `source` | `path` (fichier) ou `sql_url` + `query`/`table`. L'URL peut valoir `env:NOM_VARIABLE` pour ne pas écrire de mot de passe | – |
| `target` | `column` et valeur(s) `positive` qui comptent comme un succès | `positive : [1, yes, oui, true]` |
| `id_column` | identifiant du prospect, conservé dans les résultats | détecté |
| `exclude` | colonnes à ne jamais utiliser (connues seulement après le contact, etc.) | `[]` |
| `categorical` / `numeric` | forcer les types | détectés |
| `sentinels` | codes qui veulent dire « pas d'information » : `{pdays: {value: 999, meaning: "Jamais contacté"}}` | `{}` |
| `context` | variables communes à toute une campagne (indicateurs économiques…), sorties des explications individuelles | `[]` |
| `aliases`, `labels`, `value_labels` | autres noms acceptés, libellés lisibles, traduction des valeurs | – |
| `split` | `method: random` ou `temporal` (avec `order_by: <colonne de date>` ou l'ordre des lignes), `test_size`, `cv_folds` | `random`, 0,2, 5 |
| `calibration` | `isotonic`, `sigmoid` ou `none` (afficher seulement un rang) | `isotonic` |
| `models`, `deploy_model` | modèles comparés ; `auto` garde le meilleur en validation croisée | les 3, `auto` |

## Comment le score est présenté

- **Rang** dans le fichier et **score relatif** de 0 à 100 : 90 veut dire « mieux noté que 90 % des prospects de la période de test ». Il a un sens même pour un seul prospect envoyé par l'API.
- **Priorité** : haute pour les 10 % les mieux notés, moyenne pour les 20 % suivants, basse pour le reste.
- **Probabilité** : affichée seulement si le modèle a été recalibré (`calibration` différent de `none`) et que le taux de succès est stable dans le temps. C'est le cas de la base B2B de démo, pas de la base UCI (voir plus bas).
- **Raisons** : les trois informations qui font le plus monter et le plus baisser le score, calculées avec SHAP (TreeSHAP pour XGBoost et Random Forest, contributions exactes pour la régression logistique).

## Les résultats sur la base UCI

Dans une campagne de prospection téléphonique d'une banque, seulement **11 %** des prospects signent. Le modèle est évalué comme il serait utilisé : entraîné sur les 80 % d'appels **les plus anciens**, testé sur les 20 % **les plus récents** (8 238 appels qu'il n'a jamais vus).

| Part des prospects appelés (les mieux notés d'abord) | Part des signatures obtenues | Par rapport au hasard |
|---|---|---|
| 10 % | 17 % | ×1,7 |
| **20 %** | **33 %** | **×1,6** |
| 30 % | 44 % | ×1,5 |
| 50 % | 62 % | ×1,2 |

👉 **En appelant 20 % des prospects, l'équipe obtient un tiers des signatures, contre un cinquième au hasard.** Parmi les 10 % les mieux notés, 51 % signent, contre 31 % en moyenne sur la période.

| Modèle | AUC (test temporel) | Signatures dans le top 20 % (temporel) | AUC (test au hasard) |
|---|---|---|---|
| Régression logistique | 0,747 | 38 % | 0,802 |
| Random Forest | 0,741 | 39 % | 0,809 |
| **XGBoost (déployé)** | **0,633** | **33 %** | **0,814** |

> ⚠️ Avec un découpage **au hasard** des données, on obtient une AUC de 0,81 et 67 % des signatures dans le top 20 %. Ces chiffres sont trop optimistes : les données sont classées dans le temps, et le hasard mélange passé et futur.

XGBoost est le meilleur au hasard mais le moins bon sur la période la plus récente. Il reste déployé (`deploy_model: xgboost`) parce que le site statique recalcule ses arbres dans le navigateur. L'application et l'API savent expliquer les trois modèles : passer à la régression logistique se fait en changeant une ligne de la configuration.

Sur la **base B2B de démo** (fictive, générée par [`scripts/make_demo_b2b.py`](scripts/make_demo_b2b.py)), la régression logistique est retenue automatiquement : AUC 0,79 sur les leads les plus récents, 48 % des conversions dans le top 20 %, et des probabilités calibrées (écart moyen de 3,5 points).

## La démarche (base UCI)

Tout le raisonnement est dans le notebook [`notebooks/analyse_et_modele.ipynb`](notebooks/analyse_et_modele.ipynb).

1. **Analyse exploratoire** : qui signe ? Les anciens clients satisfaits (65 % de signatures), les étudiants et les retraités, les prospects appelés sur portable. Et insister ne paie pas : dès le 3ᵉ appel, le taux passe sous la moyenne.
2. **Pas de fuite de données** : la durée de l'appel prédit très bien la signature, mais on ne la connaît qu'après l'appel. Elle est exclue, comme le nombre d'appels de la campagne (`campaign`) : c'est un total de fin de campagne, et on arrête d'appeler ceux qui signent.
3. **Préparation** : `pdays = 999` signifie « jamais contacté » ; c'est une valeur sentinelle, que le modèle traite comme une absence d'information et non comme 999 jours.
4. **Comparaison de 3 modèles** avec une validation temporelle, le découpage au hasard étant gardé pour comparaison.
5. **Explicabilité avec SHAP** : le contexte économique pèse lourd, mais il est le même pour tous les prospects d'une campagne. Il dit *quand* lancer une campagne. Pour choisir *qui* appeler, ce sont le canal, l'historique et le profil qui comptent. L'application sépare donc les deux.

![Importance des variables](reports/figures/importance_shap.png)

## L'API

```bash
uvicorn leadscoring.api:app --port 8000      # documentation interactive : http://localhost:8000/docs
```

| Route | Rôle |
|---|---|
| `GET /health` | état du service et modèles disponibles |
| `GET /models` · `GET /models/{nom}` | modèles, métriques, colonnes attendues |
| `POST /models/{nom}/validate` | vérifier des prospects sans les scorer |
| `POST /models/{nom}/score` | scorer des prospects envoyés en JSON (un seul ou des milliers) |
| `POST /models/{nom}/score-file` | scorer un fichier ; `format=csv` renvoie directement la liste triée |

```bash
curl -X POST localhost:8000/models/demo_b2b/score-file -F file=@prospects.xlsx -F format=csv -o priorites.csv
```

Si la variable `LEADSCORING_API_KEY` est définie, chaque appel doit envoyer l'en-tête `X-API-Key`. Un fichier refusé renvoie le code 422 avec le rapport de validation détaillé.

## Déployer

| Cible | Comment |
|---|---|
| **Serveur ou VM** (OVH, Scaleway, AWS…) | `docker compose up -d --build`. Les modèles entraînés depuis l'application sont conservés dans `models/`. Mettre `LEADSCORING_API_KEY` dans un fichier `.env` pour protéger l'API |
| **Render, Railway, Fly.io, Cloud Run** | déployer le `Dockerfile` ; commande `app` (port 8501) ou `api` (port 8000). La variable `PORT` est respectée |
| **Streamlit Community Cloud** | pointer vers `streamlit_app.py` : `requirements.txt` suffit. Le disque n'y est pas permanent : entraîner en local et pousser le dossier `models/<nom>` |
| **GitHub Pages** (démo statique UCI) | Settings → Pages → branche `main`, dossier `/docs`. Après un réentraînement : `make web` |

L'entraînement peut être désactivé dans l'application d'un déploiement public avec `LEADSCORING_ALLOW_TRAINING=0`.

Le conteneur sert aussi de ligne de commande : `docker run -v $PWD/data:/app/data -v $PWD/models:/app/models leadscoring train --config configs/demo_b2b.yaml`.

## Développer

```bash
pip install -r requirements-dev.txt
make test        # 33 tests : configuration, schéma, validation, entraînement, API, parité Python / JavaScript
make lint
make train       # réentraîne les deux modèles fournis
```

La CI (GitHub Actions) lance le lint et les tests, entraîne la base de démo de bout en bout, construit l'image Docker et vérifie que l'API répond.

## Structure

```
├── leadscoring/                  le package
│   ├── config.py                 lecture et vérification des fichiers YAML
│   ├── data.py                   lecture CSV / Excel / Parquet / JSON / SQL
│   ├── schema.py                 détection des types, préparation, détection de fuites
│   ├── validation.py             vérification d'un fichier de prospects, correspondance des colonnes
│   ├── training.py               comparaison, validation (au hasard ou temporelle), calibration
│   ├── scoring.py                score, rang, priorité, explications SHAP
│   ├── api.py                    API FastAPI
│   ├── web_export.py             export du modèle pour le site statique
│   └── cli.py                    python -m leadscoring init | train | validate | score | list | export-web
├── configs/                      une configuration par base
├── models/<base>/                modèle, métriques, schéma, fichier d'exemple
├── streamlit_app.py              application web
├── docs/                         site statique (GitHub Pages) : le modèle UCI recalculé en JavaScript
├── notebooks/analyse_et_modele.ipynb
├── data/                         données UCI (compressées), base B2B fictive, exemple de prospects
├── scripts/                      génération de la base de démo, courbe de gain
├── tests/
├── Dockerfile · docker-compose.yml · Makefile · pyproject.toml
└── .github/workflows/ci.yml
```

## Limites et pistes

- Données UCI de 2008 – 2010, issues d'une seule banque, où le taux de signature passe d'environ 6 % à plus de 30 %. Le modèle classe les prospects, mais ne prédit pas ce taux : sur la période la plus récente, il prédit 9 % en moyenne pour 31 % de signatures réelles. Une recalibration sur la période précédente ne corrige pas ce décalage, d'où `calibration: none` et l'affichage d'un rang.
- En entreprise, le modèle serait réentraîné régulièrement sur l'historique récent de l'équipe (`python -m leadscoring train` sur un export du CRM ou directement sur la base SQL).
- Le modèle prédit **qui va signer**, pas **qui signera grâce à l'appel**. Pour ça, il faudrait un modèle d'*uplift* avec un groupe témoin.

## Données

S. Moro, P. Cortez et P. Rita, *A Data-Driven Approach to Predict the Success of Bank Telemarketing*, Decision Support Systems, 2014. Jeu **Bank Marketing** (version `bank-additional-full`), [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/222/bank+marketing), licence CC BY 4.0.

La base « Leads B2B » est **entièrement fictive** : elle sert uniquement à montrer le fonctionnement sur une autre base.

---

**Adam Amrani** · Étudiant ingénieur Data & IA à l'EFREI Paris · [LinkedIn](https://www.linkedin.com/in/adam-amrani) · [GitHub](https://github.com/adm95560)
