"""Nombre de paramètres d'une expérience, avec des réglages de modèle modifiés.

    python -m scripts.count_params minesweeper_grid_sheaf --set model.agent_state_dim=64 --set model.message_dim=32
    python -m scripts.count_params minesweeper_grid_mpnn --set model.agent_state_dim=360 --json outputs/x/params.json

Affiche « <n> parameters » ; avec --json, écrit aussi {"params": n, "experiment": ..., "overrides": {...}}.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from scripts.match_params import count_params, load_experiment, parse_sets


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("experiment", help="nom de configs/experiment/<nom>.yaml")
    p.add_argument("--set", action="append", default=[], metavar="model.KEY=VALUE",
                   help="réglage du modèle à modifier (répétable)")
    p.add_argument("--json", default=None, help="écrit le résultat dans ce fichier JSON")
    args = p.parse_args()

    overrides = parse_sets(args.set)
    n = count_params(load_experiment(args.experiment), overrides)
    print(f"{n} parameters")
    if args.json:
        out = Path(args.json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({"params": n, "experiment": args.experiment, "overrides": overrides},
                                  indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
