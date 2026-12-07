# 📞 Lead Scoring : qui appeler en priorité ?

> Un outil qui donne à chaque prospect une **probabilité de signer**, trie la liste d'appels et explique **pourquoi** chaque prospect est bien ou mal noté.

**🔗 Démo en ligne : https://adm95560.github.io/lead-scoring/** (à vérifier après l'activation de GitHub Pages)

![Courbe de gain](reports/figures/courbe_gain.png)

## Le problème

Dans une campagne de prospection téléphonique, seulement **11 %** des prospects signent. Une équipe commerciale ne peut pas appeler tout le monde : elle a besoin de savoir **par qui commencer**.

## Le résultat

| Part des prospects appelés (les mieux notés d'abord) | Part des signatures obtenues | Par rapport au hasard |
|---|---|---|
| 10 % | 48 % | ×4,8 |
| **20 %** | **67 %** | **×3,3** |
| 30 % | 74 % | ×2,5 |
| 50 % | 84 % | ×1,7 |

👉 **En appelant seulement 20 % des prospects, l'équipe obtient deux tiers des signatures.**
Avec 10 000 prospects et 2 000 appels possibles : environ **750 signatures au lieu de 225**.

## L'application

- Dépôt d'un fichier CSV de prospects (ou utilisation du fichier d'exemple)
- Liste d'appels triée par probabilité de signer, avec un niveau de priorité
- Pour chaque prospect, **les raisons du score** (ce qui le fait monter et baisser), calculées avec SHAP
- Estimation du nombre de signatures selon la capacité d'appel de l'équipe
- Export de la liste priorisée en CSV

## La démarche

Tout le raisonnement est dans le notebook [`notebooks/analyse_et_modele.ipynb`](notebooks/analyse_et_modele.ipynb).

1. **Analyse exploratoire** : qui signe ? Les anciens clients satisfaits (65 % de signatures), les étudiants et les retraités, les prospects appelés sur portable. Et insister ne paie pas : dès le 3ᵉ appel, le taux passe sous la moyenne.
2. **Pas de fuite de données** : la durée de l'appel prédit très bien la signature, mais on ne la connaît qu'après l'appel. Elle est exclue du modèle, qui n'utilise que ce qu'on sait **avant** d'appeler.
3. **Préparation** : `pdays = 999` signifie « jamais contacté » ; la variable est séparée en deux pour que le modèle ne prenne pas 999 pour un vrai nombre de jours.
4. **Comparaison de 3 modèles** en validation croisée à 5 plis, puis test sur 20 % des données mises de côté :

   | Modèle | AUC (validation croisée) | AUC (test) | Signatures dans le top 20 % |
   |---|---|---|---|
   | Régression logistique | 0,789 | 0,801 | 65 % |
   | Random Forest | 0,793 | 0,811 | 66 % |
   | **XGBoost (retenu)** | **0,797** | **0,814** | **67 %** |

5. **Explicabilité avec SHAP** : le contexte économique pèse lourd, mais il est le même pour tous les prospects d'une campagne. Il dit *quand* lancer une campagne. Pour choisir *qui* appeler, ce sont le canal, l'historique et le profil qui comptent. L'application sépare donc les deux.

![Importance des variables](reports/figures/importance_shap.png)

## Limites et pistes

- Données de 2008 – 2010, issues d'une seule banque : en entreprise, le modèle serait réentraîné sur l'historique de l'équipe.
- Le modèle prédit **qui va signer**, pas **qui signera grâce à l'appel**. Pour ça, il faudrait un modèle d'*uplift* avec un groupe témoin.
- Prochaine étape : une API (FastAPI) pour brancher le score dans un CRM.

## Structure

```
├── docs/                         site web autonome (GitHub Pages) : index.html, scorer.js, model.json
├── streamlit_app.py              application web Streamlit
├── src/
│   ├── features.py               préparation des données (partagée par tout le projet)
│   ├── train.py                  entraînement et comparaison des modèles
│   └── scoring.py                score et explications SHAP
├── notebooks/analyse_et_modele.ipynb
├── models/                       modèle entraîné et métriques
├── data/
│   ├── bank-additional-full.csv.gz  données d'entraînement (compressées)
│   └── exemple_prospects.csv     500 prospects de test pour l'application
└── reports/figures/              graphiques
```

## Lancer le projet

```bash
pip install -r requirements.txt
python src/train.py              # réentraîne le modèle (≈ 30 s)
streamlit run streamlit_app.py   # ouvre l'application sur http://localhost:8501
```

## Le site web (GitHub Pages)

Le dossier `docs/` contient une version web autonome du projet : le modèle XGBoost et les explications SHAP y sont recalculés **directement dans le navigateur**, en JavaScript (`docs/scorer.js`), à partir des arbres exportés dans `docs/model.json`. Les résultats sont identiques à ceux de la version Python. Pas de serveur à faire tourner : n'importe qui peut tester l'outil depuis le lien.

Pour le mettre en ligne :
1. Pousser ce dossier sur un dépôt GitHub public nommé `lead-scoring`.
2. Dans le dépôt : **Settings → Pages → Build and deployment → Deploy from a branch**, choisir la branche `main` et le dossier `/docs`, puis **Save**.
3. Après une à deux minutes, le site est en ligne à l'adresse `https://<ton-pseudo>.github.io/lead-scoring/`.

La version Streamlit (`streamlit_app.py`) reste disponible pour un lancement en local, ou sur [share.streamlit.io](https://share.streamlit.io).

## Données

S. Moro, P. Cortez et P. Rita, *A Data-Driven Approach to Predict the Success of Bank Telemarketing*, Decision Support Systems, 2014. Jeu **Bank Marketing** (version `bank-additional-full`), [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/222/bank+marketing), licence CC BY 4.0.

---

**Adam Amrani** · Étudiant ingénieur Data & IA à l'EFREI Paris · [LinkedIn](https://www.linkedin.com/in/adam-amrani) · [GitHub](https://github.com/adm95560)
