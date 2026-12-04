"""Tableau récapitulatif de runs d'entraînement (moyenne ± écart-type sur les seeds).

Chaque dossier donné contient des sous-dossiers seed*/history.json ; on lit la dernière
évaluation de chaque seed (taux de plateaux résolus et précision par case, à K_eval).

    python -m scripts.summarize_runs outputs/benchmark_grid_9x9/sheaf outputs/sweep_grid_9x9/*
    python -m scripts.summarize_runs outputs/sweep_grid_9x9/* --csv sweep.csv
"""

from __future__ import annotations

import argparse
import glob
import json
import statistics as st
from pathlib import Path

SPLITS = ["test", "test_ood_1.5x", "test_ood_2x", "test_ood_4x"]


def last_eval(history: list[dict]) -> dict | None:
    for entry in reversed(history):
        if "test" in entry:
            return entry
    return None


def summarize(run_dir: Path) -> dict | None:
    finals = []
    for h in sorted(run_dir.glob("seed*/history.json")):
        entry = last_eval(json.loads(h.read_text(encoding="utf-8")))
        if entry is not None:
            finals.append(entry)
    if not finals:
        return None
    row = {"run": str(run_dir).replace("\\", "/"), "seeds": len(finals),
           "epoch": max(int(e.get("epoch", -1)) + 1 for e in finals), "params": None}
    pj = run_dir / "params.json"
    if pj.exists():
        row["params"] = int(json.loads(pj.read_text(encoding="utf-8"))["params"])
    for sp in SPLITS:
        vals = [100 * e[sp]["solved"] for e in finals if sp in e]
        if vals:
            row[sp] = (st.mean(vals), st.stdev(vals) if len(vals) > 1 else 0.0)
    return row


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", nargs="+", help="dossiers de variantes (globs acceptés)")
    p.add_argument("--csv", default=None, help="écrit aussi le tableau en CSV")
    args = p.parse_args()

    dirs = []
    for pattern in args.runs:
        dirs += [Path(d) for d in sorted(glob.glob(pattern)) if Path(d).is_dir()]
    rows = [r for r in (summarize(d) for d in dirs) if r]
    if not rows:
        raise SystemExit("aucun history.json trouvé")

    width = max(len(r["run"]) for r in rows)
    head = f"{'run':<{width}}  {'params':>10}  seeds  ép. " + "".join(f"{sp.replace('test_ood_', 'ood '):>16}" for sp in SPLITS)
    print(head)
    print("-" * len(head))
    for r in rows:
        cells = "".join(f"{r[sp][0]:>9.1f} ±{r[sp][1]:>4.1f} " if sp in r else f"{'–':>16}" for sp in SPLITS)
        params = f"{r['params']:,}".replace(",", " ") if r["params"] else "–"
        print(f"{r['run']:<{width}}  {params:>10}  {r['seeds']:>5}  {r['epoch']:>3} {cells}")
    print("\n% de plateaux résolus à K_eval, dernière évaluation ; colonnes = taille d'entraînement, 1,5x, 2x, 4x.")

    if args.csv:
        with open(args.csv, "w", encoding="utf-8") as f:
            f.write("run,params,seeds,epoch," + ",".join(f"{sp}_mean,{sp}_std" for sp in SPLITS) + "\n")
            for r in rows:
                vals = ",".join(f"{r[sp][0]:.2f},{r[sp][1]:.2f}" if sp in r else "," for sp in SPLITS)
                f.write(f"{r['run']},{r['params'] or ''},{r['seeds']},{r['epoch']},{vals}\n")
        print(f"CSV : {args.csv}")


if __name__ == "__main__":
    main()
