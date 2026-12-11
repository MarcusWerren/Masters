# Experiments

Experiments 1 to 5 are run with `run.py` from the repository root. Experiments 6 to 8 are analyses
run from the notebooks in `analysis/notebooks/` (see `analysis/README.md`).

```bash
uv run python run.py --exp E --sub_exp S        # one sub-experiment
uv run python run.py --exp E --sub_exp -1       # every sub-experiment of E
uv run python run.py --exp E --sub_exp S --test # one run per model, two epochs
```

## Training settings

Every model in every experiment is trained the same way (`src/bmd/config/experiments/base_experiment_config.py`):

- Adam, learning rate 0.001, batch size 256
- Mean squared error on the count
- 50 epochs, keeping the checkpoint with the lowest validation loss as `best.pt`
- `num_simulations` runs per model per call (five by default; the dissertation reports ten)

A run is trained on the training split of an instance, selected on its validation split and
evaluated on its test split. The instances are defined in `src/bmd/quangrid/configs/datasets/`.

## Sub-experiments

**Experiment 1, core numerosity discrimination** (Chapter 6)

| `--sub_exp` | Instance |
|---|---|
| 1 | 1.1 Single-template baseline |
| 2 | 1.2 Interpolative |
| 3 | 1.3 Extrapolative |
| 4 | 1.4 High-count in-distribution |
| 5 | 1.5 High-count extrapolative |

**Experiments 2 and 3, single visual factors** (Chapter 8). Experiment 2 trains and tests within
the same distribution. Experiment 3 tests outside the training distribution.

| `--sub_exp` | Experiment 2 | Experiment 3 |
|---|---|---|
| 0 | 2.0 Expanded-pool baseline | |
| 1 | 2.1 Geometric scale | 3.1 Geometric scale |
| 2 | 2.2 Spatial density | 3.2 Spatial density |
| 3 | 2.3 Morphological variation | 3.3 Morphological variation |
| 4 | 2.4 Size-independent | 3.4 Size-independent |
| 5 | 2.5 Noise tolerance | 3.5 Noise tolerance |
| 6 | 2.6 Object luminance | 3.6 Object luminance |
| 7 | 2.7 Background interference | 3.7 Background interference |
| 8 | 2.8 Contour interference | 3.8 Contour interference |

**Experiment 4, multi-factor generalisation** (Chapter 9)

| `--sub_exp` | Training data |
|---|---|
| 1 | The instances of experiment 2, pooled |
| 2 | The instances of experiment 3, pooled |
| 3 | Compositional factors, instance 4.3 |
| 4 | Compositional factors, instance 4.4 |

**Experiment 5, zero-shot cross-dataset transfer** (Chapter 10). Nothing is trained. The best
checkpoint of every run trained on one instance of a suite is evaluated on the test split of every
other instance in that suite. It needs the trained runs of the matching experiment, and
`--num_simulations` sets how many runs per model are loaded.

| `--sub_exp` | Suite |
|---|---|
| 1 | Experiment 1 instances |
| 2 | Experiment 2 instances |
| 3 | Experiment 3 instances |
| 4 | Experiment 4 instances |

```bash
uv run python run.py --exp 5 --sub_exp -1 --num_simulations 10
```

## Files

| File | Contents |
|---|---|
| `experiment.py` | `run_experiment`, which trains and evaluates every model of one sub-experiment |
| `experiment_5.py` | The cross-dataset transfer evaluation |
| `../config/experiments/` | One configuration class per experiment and sub-experiment |
| `../simulation/` | `Simulation`, `Trainer`, `Evaluator` and the `Recorder` that writes results |
