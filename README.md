# Torch-Sheaf-ADMM

This repository is an **unofficial PyTorch port** for
students and educational projects, created with the help of **Codex (GPT-6)**.
Full credit for the
algorithm, paper, and original JAX implementation belongs to **Jeffrey Seely,
Bartłomiej Cupiał, and Llion Jones at Sakana AI**. See the
[original Sheaf-ADMM repository](https://github.com/SakanaAI/sheaf-admm) and
[paper](https://arxiv.org/abs/2605.31005). This port is independently
maintained and is not endorsed by the original authors.

![Sheaf-ADMM overview](assets/fig2.png)

*Figure from the original Sheaf-ADMM repository.*

[![arXiv](https://img.shields.io/badge/arXiv-2605.31005-b31b1b?style=flat-square)](https://arxiv.org/abs/2605.31005)
[![Blog](https://img.shields.io/badge/Blog-Sakana%20AI-1f6feb?style=flat-square)](https://pub.sakana.ai/sheaf-admm/)

Sheaf-ADMM decomposes an input into overlapping local views, each processed by an
agent that solves a small convex subproblem parameterized by a neural encoder.
Agents coordinate through the Alternating Direction Method of Multipliers (ADMM),
with the inter-agent constraints specified by a *cellular sheaf* — which aspects
of neighboring solutions must agree. The optimization is unrolled for a fixed
number of iterations, so the whole pipeline is differentiable and every component
is trained end-to-end.

## Installation

This repository is intended to be run from a source checkout. Install
[uv](https://docs.astral.sh/uv/getting-started/installation/), then run:

```bash
uv sync
```

On Linux, the lockfile selects the PyTorch CUDA 13.0 wheel; training uses CUDA
when a compatible NVIDIA GPU is available and otherwise runs on CPU. JAX, Flax,
and Optax are available only for reference validation with `uv sync --extra reference`.
When switching an existing `.venv` from the old JAX CUDA 12 setup, use
`uv sync --locked --reinstall` once to restore CUDA libraries shared by the wheels.

## Data

```bash
uv run python -m sheaf_admm.data.build_maze \
  --height 19 \
  --width 19 \
  --train-size 10000 \
  --test-size 1000 \
  --min-path-length 18 \
  --ood-sizes \
  --output-dir datasets/maze_std3_19px_10k

uv run python -m sheaf_admm.data.build_mnist \
  --output-dir datasets/mnist

uv run python -m sheaf_admm.data.build_geometric \
  --train-size 2000 \
  --test-size 500 \
  --noise 0.05 \
  --seed 0 \
  --output-dir datasets/geometric

uv run python -m sheaf_admm.data.build_sudoku \
  --output-dir datasets/sudoku_easy

uv run python -m sheaf_admm.data.build_N_Queens \
  --output-dir datasets/n_queens_10x10 \
  --train-size 10000 \
  --test-size 1000
```

The geometric builder generates synthetic 8x8 shape images locally. The MNIST,
Sudoku, and N-Queens builders download their source datasets on first run. The
N-Queens builder keeps only 10x10 puzzles with one valid solution; omit
`--train-size` and `--test-size` to use every qualifying example in each official
split.

## Training

Each task has a Sheaf-ADMM model and a recurrent-MPNN baseline:

```bash
# Maze
uv run python scripts/train.py +experiment=maze_sheaf
uv run python scripts/train.py +experiment=maze_mpnn

# MNIST
uv run python scripts/train.py +experiment=mnist_sheaf
uv run python scripts/train.py +experiment=mnist_mpnn

# Geometric shapes (synthetic 8x8 images, four 4x4 non-overlapping agent views)
uv run python scripts/train.py +experiment=geometric_sheaf
uv run python scripts/train.py +experiment=geometric_mpnn

# Sudoku
uv run python scripts/train.py +experiment=sudoku_sheaf
uv run python scripts/train.py +experiment=sudoku_sheaf_lora
uv run python scripts/train.py +experiment=sudoku_mpnn

# N-Queens (row/column agents, cross-entropy baseline)
uv run python scripts/train.py +experiment=n_queens_sheaf
```

Set `training.seed=42`, `123`, or `456` for the paper seeds. Set
`wandb.mode=online` to enable Weights & Biases logging. Checkpoints and
`history.json` are written to Hydra's run directory under `outputs/`.
The checkpoint is `checkpoint.pt` and contains model and EMA state dictionaries,
optimizer state, step, and the resolved config.

For the legacy Maze Sheaf `checkpoint.pkl` files produced by the JAX version,
install the reference extra and convert each trusted file offline:

```bash
uv sync --extra reference
uv run --extra reference python scripts/convert_checkpoint.py \
  path/to/checkpoint.pkl path/to/checkpoint.pt
```

## Visualization

The visualization script expects a Sheaf-ADMM checkpoint:

```bash
uv run python -m scripts.visualize \
  --checkpoint outputs/<date>/<time>/checkpoint.pt \
  --out-dir /tmp/sheaf_admm_viz
```

## Checks

```bash
uv run python -m ruff check .
uv run python -m pytest -q
uv run python validation/check_reference.py --device cpu
uv run python validation/check_lora_reference.py --device cpu
uv run python validation/smoke_all_configs.py --device cpu
uv run python validation/check_cli_tasks.py
```

With an NVIDIA GPU, repeat the three device-selectable validation commands with
`--device cuda`.
Run `uv run python -m pytest -q tests/test_compile_parity.py` to compare one
compiled and eager parameter update for each model family on CUDA.
The frozen JAX reference fixtures are bundled, so these checks use Torch only.

## How this port differs from the original JAX code

The model and ADMM update rules follow the original implementation. This port
uses PyTorch modules, autograd, optimizers, and CUDA tensors in place of JAX,
Flax, and Optax. It keeps the ten shipped experiment configurations and their
Hydra options. The Python import path remains `sheaf_admm`, while the project
and installable distribution are named `torch-sheaf-admm`.
Repeated CUDA steps use `torch.compile` by default; set
`TORCH_COMPILE_DISABLE=1` to use eager execution.

New checkpoints use PyTorch `checkpoint.pt` state dictionaries. A conversion
script is provided for trusted legacy Maze Sheaf checkpoints, as described in
[Training](#training). Other legacy checkpoints need additional conversion work.

The checks above compare fixed JAX reference outputs with PyTorch on CPU and
CUDA, including model outputs, ADMM behavior, and LoRA restriction maps. They
also exercise all ten configurations. These checks establish parity for the
covered cases; separately initialized runs can differ because the frameworks
use different random number generators.

## Projet : Sheaf-ADMM sur le démineur (branche `GRUCHY-Aurélien`)

Cette branche applique le protocole de l'article (tâche « labyrinthe ») à une nouvelle tâche, le
**démineur**, et compare Sheaf-ADMM à des MPNN : à nombre de paramètres égal (PM), à même taille de
canal (CM) et 4 fois plus gros. Rapport de 2 pages et démo interactive : voir le rendu Moodle.

**Ajouts principaux**

| Fichier | Rôle |
|---|---|
| `src/sheaf_admm/training/tasks.py` (`minesweeper_grid`) | agents 3×3 tous les 2, anneau « hors plateau » : toute taille impaire est découpée pareil |
| `src/sheaf_admm/data/build_minesweeper.py` | grilles à solution unique, jeux hors distribution 1,5×, 2×, 4× |
| `configs/experiment/minesweeper_grid_*.yaml` | réglages du labyrinthe (d_v 10, d_e 5, K ∈ [15, 40], 50 époques) |
| `scripts/run_minesweeper_grid_benchmark.ps1` | données + tests + 8 variantes × 3 seeds, en une commande (reprise auto) |
| `scripts/run_minesweeper_grid_sweep.ps1` | balayage d_v / γ, MPNN apparié recalculé |
| `scripts/run_minesweeper_grid_scaling.ps1` | courbe d'échelle (chaque modèle agrandi jusqu'au plateau) |
| `scripts/compare_minesweeper.py` | stabilité en K, généralisation, GIF (`--example-mode solved`) |
| `scripts/match_params.py`, `scripts/count_params.py` | appariement et comptage des paramètres |
| `scripts/summarize_runs.py` | tableau moyenne ± écart-type sur les seeds |
| `notebooks/demo_minesweeper.ipynb` | démo : recharge les modèles, montre les 3 résultats |
| `tests/test_minesweeper_grid.py` | tests de la tâche |

**Reproduire** (PowerShell, à la racine du dépôt ; CPU suffisant)

```powershell
# 1. données 9×9 + tests + 8 variantes × 3 seeds (Sheaf-ADMM, MPNN PM/CM/4×, max/mean, tours aléatoires)
powershell -ExecutionPolicy Bypass -File scripts\run_minesweeper_grid_benchmark.ps1 -Size 9
# 2. stabilité en K et généralisation (exemple : Sheaf-ADMM contre MPNN PM)
$S = { param($d) (42,123,456 | ForEach-Object { "$d/seed$_/checkpoint_best.pt" }) }
uv run python -m scripts.compare_minesweeper --sheaf (& $S outputs/benchmark_grid_9x9/sheaf) `
  --mpnn (& $S outputs/benchmark_grid_9x9/mpnn_pm_max) --mpnn-label "MPNN PM max" `
  --sizes 9 13 17 25 33 --kmax 100 --out-dir comparisons/grid_9x9_mpnn_pm_max
# 3. balayage d'hyperparamètres (d_v 32 / 64, γ 2 / 10)
powershell -ExecutionPolicy Bypass -File scripts\run_minesweeper_grid_sweep.ps1 -Size 9 -Seeds 42,123,456
# 4. tableau récapitulatif
uv run python -m scripts.summarize_runs "outputs/benchmark_grid_9x9/*" "outputs/sweep_grid_9x9/*"
```

**Résultats principaux** (9×9, 50 époques, % de grilles résolues à K = 100, 3 seeds)

| Modèle | 9×9 | 13×13 | 17×17 | 33×33 |
|---|---|---|---|---|
| Sheaf-ADMM (d_v 10) | 83,8 | 52,1 | 31,0 | 6,8 |
| MPNN PM (même nb de paramètres) | 46,6 | 14,8 | 6,4 | 0,1 |
| MPNN 4× params | 91,0 | 72,7 | 51,3 | 12,4 |
| Sheaf-ADMM (d_v 64) | 98,9 | 92,7 | 84,1 | 43,2 |
| MPNN PM de même taille (d_v 240) | 92,9 | 77,4 | 60,5 | 16,4 |

Entre K = 40 et K = 100, Sheaf-ADMM perd au plus 0,6 point ; le MPNN PM en perd 20.

## Citation

If you use this port, please cite the original work:

```bibtex
@inproceedings{sheafadmm2026,
  title     = {Learning Multi-Agent Coordination via Sheaf-ADMM},
  author    = {Seely, Jeffrey and Cupia{\l}, Bart{\l}omiej and Jones, Llion},
  booktitle = {International Conference on Machine Learning (ICML)},
  year      = {2026},
}
```

## License

This port retains the original repository's Apache 2.0 license in
[LICENSE](LICENSE). The original authors and Sakana AI retain credit for their
work.
