# Analysis

Code that turns the stored runs into the numbers reported in the dissertation. Everything here
reads from `results/`, so the matching experiments must have been run first (see
`src/bmd/experiments/README.md`). Run all commands from the repository root.

## Scripts

| Script | Output |
|---|---|
| `results_from_runs.py EXP SUB [W]` | Mean and standard deviation over runs of exact accuracy, Weber compliance at tolerance `W` (default 0.15) and mean signed bias, for every model |
| `games_howell.py EXP SUB` | Games–Howell pairwise comparisons of per-run accuracy between the models, with Hedges' g |

```bash
uv run python analysis/results_from_runs.py 1 1
uv run python analysis/games_howell.py 2 4
```

Both compute their metrics directly from each run's stored test predictions
(`results/exp{E}/exp{E}-{S}/{MODEL}/results/sim_{k}/test_simulation_{k}.jsonl`). To read results
from another folder, set `BMD_RESULTS`:

```bash
BMD_RESULTS=/path/to/results uv run python analysis/results_from_runs.py 1 1
```

## Notebooks

The notebooks in `notebooks/` hold the analyses that are not part of `run.py`. Open them from the
repository root, either in an editor with Jupyter support using the project's `.venv` (it includes
`ipykernel`), or with `uv run --with jupyterlab jupyter lab`.

| Notebook | Analysis |
|---|---|
| `experiment_1.ipynb` to `experiment_4.ipynb` | Summaries and statistics for experiments 1 to 4 |
| `experiment_5.ipynb` | Cross-dataset transfer matrices |
| `experiment_6.ipynb` | Developmental trajectories: trains models and tracks how counting forms over training (Chapter 7) |
| `experiment_7.ipynb` | Responses of the trained models to images containing no objects (Chapter 11) |
| `experiment_8.ipynb` | Latent representations: class-mean activations, principal components, activation energy and comparisons with untrained models |

The notebooks write their intermediate outputs to `analytics/`, which is created locally and
ignored by git. Their outputs were cleared before publishing.
