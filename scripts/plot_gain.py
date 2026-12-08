"""Trace la courbe de gain d'un modèle entraîné.

Usage : python scripts/plot_gain.py <modele> [sortie.png]
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import PercentFormatter  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def main(name: str, out: str | None = None) -> None:
    m = json.loads((ROOT / "models" / name / "metrics.json").read_text(encoding="utf-8"))
    r = m["modeles"][m["modele_retenu"]]
    temporal = m.get("split") == "temporal"
    fig, ax = plt.subplots(figsize=(7, 4.5))
    curves = [(r["courbe_gain"], "Futurs prospects (test temporel)" if temporal else "Jeu de test", "#2E6DB4")]
    if "test_aleatoire" in r:
        curves.append((r["test_aleatoire"]["courbe_gain"], "Test au hasard (optimiste)", "#9DB8D9"))
    for curve, label, color in curves:
        ax.plot([p["pct_appeles"] for p in curve], [p["pct_signatures"] for p in curve], marker="o", ms=3,
                label=label, color=color)
    ax.plot([0, 1], [0, 1], "--", color="#9CA3AF", label="Au hasard")
    ax.set_xlabel("Part des prospects contactés (les mieux notés d'abord)")
    ax.set_ylabel("Part des succès obtenus")
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right", frameon=False)
    ax.set_title(f"Courbe de gain du modèle {m['modele_retenu']}")
    fig.tight_layout()
    path = Path(out) if out else ROOT / "models" / name / "courbe_gain.png"
    fig.savefig(path, dpi=150)
    print(f"Courbe de gain → {path}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
