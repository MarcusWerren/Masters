# Understanding Numerosity Representation in Neural Networks

Code for the MSc (Computer Science) dissertation of Marcus Werren, University of Pretoria, 2026.

The study asks whether the aggregator, the stage of a counting network that turns a grid of
convolutional features into a single count, determines how the network represents numerosity. It
contains:

- **QuanGrid**, a generator of synthetic counting images in which visual factors such as object
  size, density, shape and luminance vary independently of the count.
- **Six models**: an MLP baseline and five models that share one convolutional backbone but differ
  in their aggregator (global pooling, recurrence or self-attention).
- **The experiments** that train and evaluate every model, and the analysis code that computes the
  numbers reported in the dissertation.

## Requirements

- Python 3.12
- [uv](https://docs.astral.sh/uv/) for the environment. Every dependency is pinned in `uv.lock`
  to the version used for the dissertation.
- A GPU is optional. The code uses CUDA or Apple MPS when available and falls back to the CPU.

## Setup

```bash
git clone https://github.com/MarcusWerren/Masters.git
cd Masters
uv sync
uv run pytest          # quick check that data generation and all six models work
```

All commands below are run from the repository root.

## Quick start

Train and evaluate every model on one sub-experiment:

```bash
uv run python run.py --exp 1 --sub_exp 1
```

A short check (one run per model, two epochs):

```bash
uv run python run.py --exp 1 --sub_exp 1 --test
```

Recompute the summary metrics and pairwise statistics for that sub-experiment from the stored
predictions:

```bash
uv run python analysis/results_from_runs.py 1 1
uv run python analysis/games_howell.py 1 1
```

## Repository layout

```
run.py                 train and evaluate experiments 1 to 5
src/bmd/
  quangrid/            the QuanGrid image generator and every dataset configuration
  models/              the six architectures and the model loader
  simulation/          training loop, evaluation and result recording
  config/              model settings and experiment settings
  experiments/         experiment runner and the cross-dataset transfer evaluation
  visualization/       plotting and summary helpers used by the analysis notebooks
  schemas/, utils/     shared data structures, paths and file helpers
analysis/              scripts and notebooks that compute the reported results
scripts/               one-off studies run after the main experiments
jobs/                  PBS job files for running on a cluster
tests/                 smoke tests
```

Each of `src/bmd/quangrid`, `src/bmd/models`, `src/bmd/experiments` and `analysis` has its own
README.

## Other scripts

- `scripts/rerun_noise_tolerance.py` re-trains the out-of-distribution noise-tolerance instance
  (experiment 3, sub-experiment 5) after its configuration was corrected, and can redo the matching
  transfer evaluation. Run it with `--check` first to see what it will do.
- `scripts/activation_band_probe.py` tests whether the size-independent result depends on the test
  range of total activated area lying inside the training range.
- `jobs/` holds the PBS job files used on a GPU cluster. Set your project code and email in the
  `#PBS` lines and submit from the repository root, for example `qsub jobs/experiment_1.job`.

## Experiments and dissertation chapters

The code numbers experiments in the order they were built, which differs from the chapter order.

| Code | Dissertation chapter | How it is run |
|---|---|---|
| exp1 | Ch. 6, Core Numerosity Discrimination | `run.py --exp 1` |
| exp6 | Ch. 7, Developmental Trajectories of Numerosity Representations | `analysis/notebooks/experiment_6.ipynb` |
| exp2, exp3 | Ch. 8, Robustness to Single Visual Factors | `run.py --exp 2`, `run.py --exp 3` |
| exp4 | Ch. 9, Multi-Factor Generalisation | `run.py --exp 4` |
| exp5 | Ch. 10, Zero-Shot Cross-Dataset Transfer | `run.py --exp 5` (needs the trained runs of exp1 to exp4) |
| exp7 | Ch. 11, Zero-Numerosity Detection | `analysis/notebooks/experiment_7.ipynb` |
| exp8 | Latent-representation analyses used in the results chapters | `analysis/notebooks/experiment_8.ipynb` |

See `src/bmd/experiments/README.md` for the sub-experiments of each.

## Models

The code uses short identifiers for the models. They appear in folder names and in the results.

| Code identifier | Name in the dissertation |
|---|---|
| `FFNN` | MLP |
| `CW_CNN` | ConvCAPool |
| `SW_CNN` | ConvSAPool |
| `CNN_LSTM` | ConvLSTM |
| `CNN_tsaLSTM` | ConvLSTM-LA |
| `MiniViT` | ConvViT |

## Results

Training writes checkpoints, per-epoch logs and test predictions to
`results/exp{E}/exp{E}-{S}/{MODEL}/`, numbered by run (`sim_1`, `sim_2`, ...). Each call to
`run.py` adds `num_simulations` runs per model (five by default, set in
`src/bmd/config/experiments/base_experiment_config.py`), continuing the numbering of runs already
present. The dissertation reports ten runs per model, so set `num_simulations` to 10 or run each
experiment twice.

The results of the dissertation's own runs are not part of this repository. `results/`,
`datasets/` and `analytics/` are created locally and ignored by git.

## Citation

If you use this code, please cite the dissertation:

```
Marcus Adrian Werren. Understanding Numerosity Representation in Neural Networks.
Masters dissertation, University of Pretoria, Department of Computer Science,
Pretoria, South Africa, December 2026.
```

## License

MIT. See `LICENSE`.
