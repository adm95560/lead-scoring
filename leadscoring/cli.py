"""Ligne de commande : python -m leadscoring <commande> --help"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

from .config import ROOT, ConfigError, from_dict, load_config

MODELS_DIR = ROOT / "models"


def _model_dir(arg: str | None) -> Path:
    if arg:
        p = Path(arg)
        return p if p.exists() else MODELS_DIR / arg
    return MODELS_DIR / "bank_marketing"


def cmd_init(args) -> int:
    """Crée un brouillon de configuration à partir d'un fichier de données."""
    from .data import read_file
    from .schema import infer_schema, leakage_suspects, make_target

    df = read_file(args.data)
    positive = args.positive or None
    draft = {"name": args.name, "target": {"column": args.target}}
    if positive:
        draft["target"]["positive"] = positive
    cfg = from_dict(draft)
    y = make_target(df, cfg.target.column, cfg.target.positive)
    schema = infer_schema(df, cfg)
    suspects = leakage_suspects(df, y, schema)
    try:
        rel = str(Path(args.data).resolve().relative_to(ROOT))
    except ValueError:
        rel = str(Path(args.data).resolve())
    out = {
        "name": args.name,
        "title": args.name.replace("_", " ").capitalize(),
        "source": {"path": rel},
        "target": draft["target"] | {"positive": cfg.target.positive},
        "id_column": schema.id_column,
        "exclude": suspects,
        "categorical": [c for c in schema.categorical if c not in suspects],
        "numeric": [c for c in schema.numeric if c not in suspects],
        "sentinels": {},
        "context": [],
        "labels": {c: schema.label(c) for c in schema.features if c not in suspects},
        "split": {"method": "random", "test_size": 0.2},
        "calibration": "isotonic",
    }
    path = Path(args.output or ROOT / "configs" / f"{args.name}.yaml")
    header = ("# Brouillon généré automatiquement : à relire !\n"
              "# - exclude : retirer les colonnes connues seulement APRÈS le contact (durée d'appel, etc.)\n"
              "# - sentinels : codes qui veulent dire « pas d'information » (ex. pdays: {value: 999, meaning: ...})\n"
              "# - context : variables identiques pour toute une campagne (indicateurs économiques...)\n")
    for col in suspects:
        header += f"# ATTENTION : {col} prédit le résultat presque parfaitement : exclue par précaution (fuite de données ?)\n"
    for note in schema.notes:
        header += f"# NOTE : {note.replace('`', '')}\n"
    path.write_text(header + yaml.safe_dump(out, allow_unicode=True, sort_keys=False), encoding="utf-8")
    print(f"Configuration écrite dans {path}")
    return 0


def cmd_train(args) -> int:
    from .training import save, train

    cfg = load_config(args.config)
    if args.table or args.query:
        cfg.source.table, cfg.source.query = args.table, args.query
    bundle = train(cfg, source_override=args.data)
    out = Path(args.output) if args.output else MODELS_DIR / cfg.name
    save(bundle, out)
    print(f"Modèle enregistré dans {out}")
    return 0


def _read_mapping(pairs: list[str] | None) -> dict:
    mapping = {}
    for p in pairs or []:
        if "=" not in p:
            raise SystemExit(f"--map attend colonne_du_fichier=colonne_attendue, pas « {p} »")
        src, dst = p.split("=", 1)
        mapping[src] = dst
    return mapping


def _print_report(report) -> None:
    for issue in report.issues:
        mark = "ERREUR" if issue.level == "erreur" else "attention"
        print(f"[{mark}] {issue.message.replace('`', '')}", file=sys.stderr)


def cmd_validate(args) -> int:
    from .data import read_file
    from .scoring import LeadScorer

    scorer = LeadScorer(_model_dir(args.model))
    _, report = scorer.check(read_file(args.input), _read_mapping(args.map), args.allow_missing)
    _print_report(report)
    print(json.dumps(report.to_dict(), indent=2, ensure_ascii=False) if args.json else
          ("Fichier valide." if report.ok else "Fichier refusé."))
    return 0 if report.ok else 1


def cmd_score(args) -> int:
    from .data import read_file
    from .scoring import LeadScorer

    scorer = LeadScorer(_model_dir(args.model))
    res = scorer.score_frame(read_file(args.input), _read_mapping(args.map), args.allow_missing)
    _print_report(res.report)
    if not res.ok:
        return 1
    table = res.table.drop(columns="_ligne")
    out = args.output or str(Path(args.input).with_name(Path(args.input).stem.split(".")[0] + "_scores.csv"))
    table.to_csv(out, index=False, sep=";", encoding="utf-8-sig")
    print(f"{len(table)} prospects scorés → {out}")
    return 0


def cmd_list(args) -> int:
    for d in sorted(MODELS_DIR.glob("*/model.joblib")):
        m = json.loads((d.parent / "metrics.json").read_text(encoding="utf-8"))
        best = m["modeles"][m["modele_retenu"]]
        print(f"{d.parent.name:<25} {m['modele_retenu']:<22} AUC test {best['auc_test']:.3f}  "
              f"({m['nb_appels']} lignes)")
    return 0


def cmd_export_web(args) -> int:
    from .scoring import ModelBundle
    from .web_export import export

    bundle = ModelBundle.load(_model_dir(args.model))
    out = Path(args.output or ROOT / "docs")
    export(bundle, out)
    print(f"Modèle web écrit dans {out / 'model.json'}")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="leadscoring", description="Lead scoring sur n'importe quelle base de prospects")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("init", help="générer un brouillon de configuration à partir d'un fichier")
    s.add_argument("--data", required=True, help="fichier de données historiques (avec la colonne résultat)")
    s.add_argument("--target", required=True, help="colonne résultat (signé / converti / gagné...)")
    s.add_argument("--positive", nargs="*", help="valeur(s) qui comptent comme un succès (défaut : 1, yes, oui, true)")
    s.add_argument("--name", required=True, help="nom court de la base, ex. crm_2025")
    s.add_argument("--output", help="chemin du YAML (défaut : configs/<name>.yaml)")
    s.set_defaults(func=cmd_init)

    s = sub.add_parser("train", help="entraîner un modèle à partir d'une configuration")
    s.add_argument("--config", required=True)
    s.add_argument("--data", help="remplace la source de la config : fichier, URL SQL ou env:VARIABLE")
    s.add_argument("--table", help="table SQL (avec une URL SQL)")
    s.add_argument("--query", help="requête SQL (avec une URL SQL)")
    s.add_argument("--output", help="dossier de sortie (défaut : models/<name>)")
    s.set_defaults(func=cmd_train)

    for name, func, helptxt in (("validate", cmd_validate, "vérifier un fichier de prospects"),
                                ("score", cmd_score, "scorer un fichier de prospects")):
        s = sub.add_parser(name, help=helptxt)
        s.add_argument("--model", help="nom ou dossier du modèle (défaut : bank_marketing)")
        s.add_argument("--input", required=True)
        s.add_argument("--map", nargs="*", metavar="FICHIER=ATTENDU", help="renommer des colonnes")
        s.add_argument("--allow-missing", action="store_true", help="accepter quelques colonnes absentes")
        if name == "score":
            s.add_argument("--output")
        else:
            s.add_argument("--json", action="store_true")
        s.set_defaults(func=func)

    s = sub.add_parser("list", help="lister les modèles entraînés")
    s.set_defaults(func=cmd_list)

    s = sub.add_parser("export-web", help="exporter un modèle XGBoost pour le site statique docs/")
    s.add_argument("--model")
    s.add_argument("--output")
    s.set_defaults(func=cmd_export_web)

    args = p.parse_args(argv)
    try:
        return args.func(args)
    except (ConfigError, FileNotFoundError, ValueError) as e:
        print(f"Erreur : {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
