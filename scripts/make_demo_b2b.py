"""Génère une base de leads B2B FICTIVE, pour montrer que le projet marche sur d'autres bases que UCI.

Les colonnes, les formats et les codes sont volontairement différents du jeu UCI : dates, montants avec
virgule, oui/non en français, code -1 pour « jamais », texte libre, colonne connue seulement après coup...

Usage : python scripts/make_demo_b2b.py   →  data/demo_b2b_leads.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd

rng = np.random.default_rng(7)
N = 8000
ROOT = Path(__file__).resolve().parents[1]

secteur = rng.choice(["Industrie", "Santé", "Retail", "Logiciel", "Finance", "BTP", "Éducation", "Transport"],
                     N, p=[.18, .12, .15, .2, .1, .1, .07, .08])
taille = rng.choice(["1-10", "11-50", "51-200", "201-1000", "1000+"], N, p=[.25, .3, .22, .15, .08])
source = rng.choice(["Site web", "Salon", "LinkedIn Ads", "Webinar", "Recommandation", "Achat de fichier"],
                    N, p=[.3, .12, .2, .15, .08, .15])
poste = rng.choice(["Dirigeant", "DSI", "Achats", "Marketing", "Opérationnel", "Stagiaire"],
                   N, p=[.2, .15, .15, .2, .25, .05])
pays = rng.choice(["France", "Belgique", "Suisse", "Canada", "Maroc"], N, p=[.6, .12, .1, .1, .08])
visites = rng.poisson(3, N) + (source == "Webinar") * 2
pages = visites * rng.integers(1, 6, N)
livre_blanc = rng.random(N) < 0.25
demo = rng.random(N) < 0.12 + 0.05 * (visites > 4)
jours = np.where(rng.random(N) < 0.55, -1, rng.integers(1, 365, N))
budget = np.round(rng.lognormal(3, 0.9, N), 1)
budget = np.where(rng.random(N) < 0.35, np.nan, budget)
engagement = np.clip(rng.normal(45, 20, N) + 8 * livre_blanc, 0, 100).round()
dates = pd.Timestamp("2023-01-01") + pd.to_timedelta(np.sort(rng.integers(0, 900, N)), unit="D")

taille_eff = pd.Series(taille).map({"1-10": -.6, "11-50": 0, "51-200": .3, "201-1000": .5, "1000+": .2}).values
logit = (-2.6 + taille_eff
         + pd.Series(source).map({"Recommandation": 1.3, "Webinar": .6, "Salon": .4, "Site web": .2,
                                  "LinkedIn Ads": -.1, "Achat de fichier": -.9}).values
         + pd.Series(poste).map({"Dirigeant": .6, "DSI": .5, "Achats": .3, "Marketing": 0, "Opérationnel": -.2,
                                 "Stagiaire": -1.2}).values
         + pd.Series(secteur).map({"Logiciel": .4, "Finance": .3, "Santé": .2}).fillna(0).values
         + 1.4 * demo + .5 * livre_blanc + .08 * np.minimum(visites, 10) + .015 * (engagement - 45)
         + np.where(jours == -1, 0, .6 - jours / 300)
         + np.where(np.isnan(budget), -.3, .25 * np.log1p(np.nan_to_num(budget)) - .7)
         + .3 * (np.arange(N) / N))                    # léger effet du temps
won = rng.random(N) < 1 / (1 + np.exp(-logit))

def fr(x):  # nombres "à la française"
    return "" if pd.isna(x) else str(x).replace(".", ",")

df = pd.DataFrame({
    "Lead ID": [f"LD-{i:05d}" for i in rng.permutation(N)],
    "Date de création": dates.strftime("%d/%m/%Y"),
    "Secteur": secteur,
    "Taille entreprise": taille,
    "Pays": pays,
    "Source du lead": source,
    "Poste du contact": poste,
    "Visites site": visites,
    "Pages vues": pages,
    "Livre blanc téléchargé": np.where(livre_blanc, "oui", "non"),
    "Démo demandée": np.where(demo, "Oui", "Non"),
    "Jours depuis dernier échange": jours,
    "Budget annoncé (k€)": [fr(b) for b in budget],
    "Score engagement email": engagement.astype(int),
    "Commentaire commercial": [f"Note {i}: rappel prévu" if i % 3 else "" for i in range(N)],
    "Montant signé (k€)": [fr(round(b * 0.8, 1)) if w and not np.isnan(b) else "" for b, w in zip(budget, won, strict=True)],
    "Statut": np.where(won, "Gagné", "Perdu"),
})
out = ROOT / "data" / "demo_b2b_leads.csv"
df.to_csv(out, index=False, sep=";", encoding="utf-8")
print(f"{len(df)} leads fictifs, {won.mean():.1%} gagnés → {out}")
