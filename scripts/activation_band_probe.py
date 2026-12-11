"""
Activation band probe.

Trains one architecture on images whose TOTAL ACTIVATED AREA falls in one band and
evaluates it on a disjoint higher band, to test whether the Size-Independent result
depends on the evaluation band being contained in the training band.

Background
----------
Dataset 3.4 (Size-Independent) trains on total activation [0, 250] and evaluates on
[64, 150]. The evaluation interval is a sub-interval of the training interval, so the
instance is currently described as presenting no distributional shift. That containment
holds for the marginal only. Because the shape pool spans 1x1 to 10x10, a narrow band
also constrains WHICH object sizes can appear at each count, so the joint distribution
over (count, composition) differs even where the activation totals overlap. At a count
of one, [64, 150] admits only 8x8, 9x9 and 10x10, against the full pool in training.

This script makes the bands disjoint so the question can be asked directly.

Why the band scales with count (--mode per-object, the default)
--------------------------------------------------------------
A single fixed band cannot be held across counts. The generator enforces a band by
rejection sampling from the shape pool, capped at 100 attempts, and KEEPS THE LAST
ATTEMPT when the cap is hit. A ceiling of 64 is unreachable at a count of eight, since
that needs a mean object area of 8 or less while a uniform draw from the 1x1-10x10 pool
averages 38.5. The first version of this script requested [0, 64] for training and
received a split that was 74% in band overall and only 9% in band at count eight, with
activations reaching 444. Training then contained the test band entirely, and the
resulting "no drop under shift" was an artefact.

The default now sets a per-object area band, so the total band is LO*count to HI*count
and is equally reachable at every count. Strict mode re-checks every sample and raises
rather than returning a split that does not match its own description.

Both splits keep the FULL 1x1-10x10 pool
----------------------------------------
The manipulation has to be in the activation statistics alone. If the test split draws
from shapes the training split never contained, the experiment becomes a test of object
novelty, which Geometric Scale already covers, and the two effects cannot be separated.

So the pools are identical by default and only the band differs. Training constrains the
mean object area to 1-25 and the test set to 45-100, which is disjoint at every count
because both scale linearly with it. Every shape size appears in both splits, in
different combinations and at different frequencies. A model that reads count off total
activation has learned roughly count = total / 13 during training and meets images
averaging 70 per object at test, so it should overestimate by a factor of about five.
A model that segments objects should be unaffected.

The script verifies this rather than assuming it, by counting connected components in
every generated image and reporting which shape sizes actually appeared in each split.
--train-sizes and --test-sizes can still narrow a pool, but doing so reintroduces the
confound and the script says so.

Two controls are built in, because without them the result is not interpretable:

  1. An in-band test set drawn from the TRAINING band. Any drop on the shifted set has
     to be read against this, not against zero.
  2. A report of the REALISED activation distribution for every split. The generator
     enforces the band by rejection sampling with a cap of 100 attempts
     (generators.py, __generate_data_point) and keeps the final attempt if the cap is
     reached, so a requested band is not always the delivered band. At high counts with
     a low ceiling this matters: eight shapes drawn uniformly from the pool average a
     total near 308, so a band of [64, 150] rejects most draws.

Validation band
---------------
Validation defaults to the TRAINING band, not the test band. This is deliberate. The
High-Count Extrapolative sub-experiment selects its checkpoint on validation accuracy
measured over the shifted range, which makes its in-range figures hard to read. Pass
--valid-band shifted to reproduce that behaviour instead.

Usage
-----
    python activation_band_probe.py                       # disjoint bands, strict
    python activation_band_probe.py --model CNN_LSTM --runs 3
    python activation_band_probe.py --audit-original      # measure 3.4 as it really is
    python activation_band_probe.py --mode absolute --train-band 0 64 --test-band 64 150
    python activation_band_probe.py --no-strict           # reproduce the silent drift

Outputs a table to stdout and, unless --no-csv is passed, writes per-count results to
activation_band_probe_results.csv next to this file.
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from collections import defaultdict

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repository root

from src.bmd.quangrid.configs.image_properties_configs import ImageProperties, Property_Range
from src.bmd.quangrid.datasets import BinaryMatrixDataset
from src.bmd.quangrid.generators import DataGenerator
from src.bmd.quangrid.transforms import standard_train_transform, standard_test_transform
from src.bmd.models.loaders import ModelLoader
from src.bmd.utils.utils import get_device

# Full 1x1 .. 10x10 square pool, matching Dataset 3.4.
SHAPE_POOL = {str(k): [[1] * k for _ in range(k)] for k in range(1, 11)}


def pool_for(sides):
    """Shape pool restricted to the given square side lengths."""
    return {str(k): [[1] * k for _ in range(k)] for k in sides}


def shape_sizes_in(image):
    """Side lengths of the squares in one image, via connected components.

    Shapes are separated by at least min_distance (3 by default) and never overlap, so
    each 4-connected component is exactly one shape and its pixel count is its area.
    Used to verify that the test split introduces no shape size absent from training.
    """
    grid = np.asarray(image) > 0
    h, w = grid.shape
    seen = np.zeros_like(grid, dtype=bool)
    sizes = []
    for r in range(h):
        for c in range(w):
            if not grid[r, c] or seen[r, c]:
                continue
            stack, area = [(r, c)], 0
            seen[r, c] = True
            while stack:
                y, x = stack.pop()
                area += 1
                for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    ny, nx = y + dy, x + dx
                    if 0 <= ny < h and 0 <= nx < w and grid[ny, nx] and not seen[ny, nx]:
                        seen[ny, nx] = True
                        stack.append((ny, nx))
            sizes.append(int(round(area ** 0.5)))
    return sizes

MIN_SHAPES, MAX_SHAPES = 1, 8
MATRIX_SIZE = 32

MODEL_MODULES = {
    "FFNN": ("mlp", "FFNN"),
    "SW_CNN": ("cnn", "SW_CNN"),
    "CW_CNN": ("cnn", "CW_CNN"),
    "CNN_LSTM": ("lstm", "CNN_LSTM"),
    "CNN_tsaLSTM": ("lstm", "CNN_tsaLSTM"),
    "MiniViT": ("attention", "MiniViT"),
}


# ----------------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------------

def _status(msg, end=""):
    """Overwrite the current line. Flushed, so it survives piping and nohup."""
    sys.stdout.write("\r\033[K" + msg + end)
    sys.stdout.flush()


def _hms(seconds):
    seconds = int(seconds)
    if seconds < 60:
        return f"{seconds}s"
    if seconds < 3600:
        return f"{seconds // 60}m{seconds % 60:02d}s"
    return f"{seconds // 3600}h{(seconds % 3600) // 60:02d}m"


class BandUnreachable(RuntimeError):
    """Raised when a requested band cannot be filled, instead of silently drifting."""


def build_split(band_for_count, num_samples, seed, train_transform: bool, label="",
                pool=None, strict=True, max_rounds=40):
    """Generate one split whose total activation obeys `band_for_count(count)`.

    Generation runs one count at a time so progress is visible and so each count can
    carry its own band. Two guards exist because the first version of this script
    produced a mis-specified dataset without saying so.

    STRICT MODE (default). The generator enforces the band by rejection sampling capped
    at 100 attempts, and keeps the final attempt when the cap is hit. A band that is
    hard to reach therefore yields out-of-band images rather than an error. In strict
    mode every returned sample is re-checked here, out-of-band samples are discarded,
    and the count is topped up. If a count cannot be filled within `max_rounds`, this
    raises rather than handing back a split that does not match its own description.

    COUNT DRIFT. Placement can fail, in which case the generator returns fewer shapes
    than requested and labels the image accordingly. Samples are therefore bucketed by
    the count actually returned, not the count requested.
    """
    pool = pool or SHAPE_POOL
    counts = list(range(MIN_SHAPES, MAX_SHAPES + 1))
    per_count = num_samples // len(counts)
    chunk = max(25, per_count // 8)

    merged, index = {}, 0
    started = time.time()
    for pos, count in enumerate(counts):
        lo, hi = band_for_count(count)
        props = ImageProperties(
            total_activation=Property_Range(min=float(lo), max=float(hi))
        )
        kept, rounds, drawn = 0, 0, 0
        while kept < per_count:
            rounds += 1
            if rounds > max_rounds:
                raise BandUnreachable(
                    f"\n\n  {label}: count {count} could not be filled.\n"
                    f"  Requested band [{lo:.0f}, {hi:.0f}], kept {kept}/{per_count} "
                    f"after {drawn} draws across {max_rounds} rounds.\n"
                    f"  The shape pool cannot reach this band often enough at this count. "
                    f"Widen the band,\n  or restrict the pool for this split so the target "
                    f"becomes reachable."
                )
            need = per_count - kept
            # Oversample by the observed accept rate. A disjoint band sits in the tail of
            # the pool's natural activation distribution, so accept can fall to a few
            # percent at high counts; drawing `need` at a time would take many rounds.
            rate = (kept / drawn) if drawn > 20 else 0.25
            take = int(min(4000, max(chunk, need / max(rate, 0.02))))
            gen = DataGenerator(
                matrix_size=MATRIX_SIZE,
                shape_pool=pool,
                num_samples=take,
                min_shapes=count,
                max_shapes=count,
                image_properties=props,
                cache_size=take,
                # Offset per count and round so a fixed seed stays reproducible while
                # each round still draws its own stream.
                seed=None if seed is None else seed + count * 1000 + rounds,
            )
            for sample in gen.generate_data().values():
                drawn += 1
                total_act = float(np.sum(sample["image"]))
                actual = int(sample["num_shapes"])
                if strict and not (lo <= total_act <= hi and actual == count):
                    continue
                merged[index] = sample
                index += 1
                kept += 1
                if kept >= per_count:
                    break

            done = pos * per_count + kept
            total = per_count * len(counts)
            elapsed = time.time() - started
            accept = 100.0 * kept / drawn if drawn else 0.0
            rate = done / elapsed if elapsed > 0 else 0
            eta = (total - done) / rate if rate > 0 else 0
            _status(
                f"    {label:<14} count {count}/{counts[-1]}  "
                f"{done:>5}/{total}  {100 * done / total:5.1f}%  "
                f"accept {accept:5.1f}%  {_hms(elapsed)} elapsed  ~{_hms(eta)} left"
            )

    _status(f"    {label:<14} generated {index} samples in {_hms(time.time() - started)}"
            f"{'  (strict band enforced)' if strict else '  (band NOT enforced)'}", end="\n")

    dataset = BinaryMatrixDataset(
        data=merged,
        transform=standard_train_transform if train_transform else standard_test_transform,
    )
    return dataset, merged


def realised_activation(raw_data, band_for_count):
    """Measure what the generator actually delivered against what was requested."""
    per_count = defaultdict(list)
    for sample in raw_data.values():
        # np.sum(matrix) is exactly the quantity generators.py tests the band against.
        per_count[int(sample["num_shapes"])].append(float(np.sum(sample["image"])))

    rows, total_n, total_in = [], 0, 0
    for count in sorted(per_count):
        vals = np.array(per_count[count])
        lo, hi = band_for_count(count)
        in_band = int(((vals >= lo) & (vals <= hi)).sum())
        rows.append(
            {
                "count": count,
                "n": len(vals),
                "band": f"{lo:.0f}-{hi:.0f}",
                "mean": vals.mean(),
                "min": vals.min(),
                "max": vals.max(),
                "in_band_pct": 100.0 * in_band / len(vals),
            }
        )
        total_n += len(vals)
        total_in += in_band
    return rows, (100.0 * total_in / total_n if total_n else 0.0)


def report_split(name, band_for_count, raw_data, census=True):
    rows, overall = realised_activation(raw_data, band_for_count)
    print(f"\n  {name}  in band: {overall:.1f}%")
    print(f"    {'count':>5} {'n':>5} {'band':>12} {'mean act':>9} {'min':>6} {'max':>6} {'in band':>8}")
    for r in rows:
        print(
            f"    {r['count']:>5} {r['n']:>5} {r['band']:>12} {r['mean']:>9.1f} "
            f"{r['min']:>6.0f} {r['max']:>6.0f} {r['in_band_pct']:>7.1f}%"
        )
    if overall < 99.0:
        print(
            f"    WARNING: {100 - overall:.1f}% of samples fall outside the requested band, "
            "so this\n    split does not match its own description. Results built on it are "
            "not interpretable."
        )

    sizes = set()
    if census:
        # Sample EVENLY ACROSS COUNTS. Generation runs count by count, so taking the
        # first N samples would cover only the lowest counts, and the train and test
        # splits have different samples per count, so a head slice compares different
        # count ranges between them. Bucket by count and take a fixed share of each.
        by_count = defaultdict(list)
        for sample in raw_data.values():
            by_count[int(sample["num_shapes"])].append(sample)
        per_count_sizes = {}
        for count in sorted(by_count):
            found = set()
            for sample in by_count[count][:200]:
                found.update(shape_sizes_in(sample["image"]))
            found = {s for s in found if 1 <= s <= 10}
            per_count_sizes[count] = found
            sizes |= found
        print(f"    shape sizes present, by count:")
        for count, found in per_count_sizes.items():
            print(f"      count {count}: {sorted(found)}")
        print(f"    union across counts: {sorted(sizes)}")
    return overall, sizes


# ----------------------------------------------------------------------------------
# Train / evaluate
# ----------------------------------------------------------------------------------

def evaluate(model, loader, device, weber_w=(0.15, 0.10), label=""):
    model.eval()
    preds, labels = [], []
    n_batches = len(loader)
    with torch.no_grad():
        for i, (images, targets) in enumerate(loader, 1):
            out = model(images.to(device)).squeeze(-1).cpu()
            preds.append(out)
            labels.append(targets)
            if i % 5 == 0 or i == n_batches:
                _status(f"    evaluating {label:<10} batch {i}/{n_batches}")
    _status("", end="")
    preds = torch.cat(preds).numpy()
    labels = torch.cat(labels).numpy()

    rounded = np.round(preds)
    err = preds - labels

    metrics = {
        "accuracy": 100.0 * float((rounded == labels).mean()),
        "mae": float(np.abs(err).mean()),
        "bias": float(err.mean()),
        "sd_err": float(err.std()),
    }
    for w in weber_w:
        ok = labels > 0
        metrics[f"weber_{int(w * 100)}"] = 100.0 * float(
            (np.abs(err[ok]) / labels[ok] <= w).mean()
        )

    per_count = {}
    for c in np.unique(labels):
        m = labels == c
        per_count[int(c)] = {
            "n": int(m.sum()),
            "accuracy": 100.0 * float((rounded[m] == labels[m]).mean()),
            "mean_pred": float(preds[m].mean()),
            "bias": float(err[m].mean()),
        }
    return metrics, per_count


def train_once(model_id, loaders, epochs, lr, device, verbose):
    train_loader, valid_loader = loaders

    # Build the architecture from its own default config, so this script stays in step
    # with src/bmd/config/model_configs.py rather than duplicating hyperparameters.
    cfg = ModelLoader(model_id=model_id, device=device).get_model_config()
    cfg_kwargs = cfg.model_dump() if hasattr(cfg, "model_dump") else dict(cfg.__dict__)

    module_name, cls_name = MODEL_MODULES[model_id]
    module = __import__(f"src.bmd.models.{module_name}", fromlist=[cls_name])
    model = getattr(module, cls_name)(**cfg_kwargs).to(device)

    criterion = torch.nn.MSELoss(reduction="mean")
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    n_params = sum(p.numel() for p in model.parameters())
    n_batches = len(train_loader)
    print(f"    {model_id}: {n_params:,} parameters, {n_batches} batches/epoch, "
          f"{epochs} epochs")

    best_acc, best_state, best_epoch = -1.0, None, -1
    started = time.time()
    for epoch in range(epochs):
        model.train()
        running, seen = 0.0, 0
        for i, (images, targets) in enumerate(train_loader, 1):
            images, targets = images.to(device), targets.to(device)
            optimizer.zero_grad()
            loss = criterion(model(images).squeeze(-1), targets)
            loss.backward()
            optimizer.step()
            running += loss.item() * targets.numel()
            seen += targets.numel()
            if i % 5 == 0 or i == n_batches:
                _status(f"    epoch {epoch + 1:>2}/{epochs}  training  "
                        f"batch {i}/{n_batches}  loss {running / seen:7.4f}")

        model.eval()
        correct = total = 0
        with torch.no_grad():
            for images, targets in valid_loader:
                out = model(images.to(device)).squeeze(-1).cpu()
                correct += int((torch.round(out) == targets).sum())
                total += targets.numel()
        acc = 100.0 * correct / total

        improved = acc > best_acc
        if improved:
            best_acc, best_epoch = acc, epoch
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

        elapsed = time.time() - started
        eta = (elapsed / (epoch + 1)) * (epochs - epoch - 1)
        _status(
            f"    epoch {epoch + 1:>2}/{epochs}  loss {running / seen:7.4f}  "
            f"valid acc {acc:6.2f}%  best {best_acc:6.2f}%"
            f"{'  <- new best' if improved else ''}"
            f"   [{_hms(elapsed)} elapsed, ~{_hms(eta)} left]",
            end="\n" if (improved or verbose or epoch == epochs - 1) else "",
        )

    _status("", end="")
    model.load_state_dict(best_state)
    return model, best_acc, best_epoch


# ----------------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="CW_CNN",
                   choices=["FFNN", "SW_CNN", "CW_CNN", "CNN_LSTM", "CNN_tsaLSTM", "MiniViT"])
    p.add_argument("--mode", choices=["per-object", "absolute"], default="per-object",
                   help="per-object scales the band with count (reachable at every count); "
                        "absolute uses one fixed band for all counts, as Dataset 3.4 does")
    p.add_argument("--train-area", nargs=2, type=float, default=[1, 25], metavar=("LO", "HI"),
                   help="per-object area band for training; total band = LO*count .. HI*count")
    p.add_argument("--test-area", nargs=2, type=float, default=[45, 100], metavar=("LO", "HI"),
                   help="per-object area band for the shifted test set")
    p.add_argument("--train-sizes", nargs=2, type=int, default=[1, 10], metavar=("MIN", "MAX"),
                   help="square side lengths available during training; leave at the full "
                        "pool unless you intend to introduce object novelty as well")
    p.add_argument("--test-sizes", nargs=2, type=int, default=[1, 10], metavar=("MIN", "MAX"),
                   help="square side lengths available in the shifted test set")
    p.add_argument("--train-band", nargs=2, type=float, default=[0, 64], metavar=("MIN", "MAX"),
                   help="absolute mode only")
    p.add_argument("--test-band", nargs=2, type=float, default=[64, 150], metavar=("MIN", "MAX"),
                   help="absolute mode only")
    p.add_argument("--no-strict", action="store_true",
                   help="do not enforce the band after generation (reproduces the silent "
                        "drift that made the first run of this script uninterpretable)")
    p.add_argument("--valid-band", choices=["train", "shifted"], default="train",
                   help="band used for the validation split that selects the checkpoint")
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--n-train", type=int, default=8000)
    p.add_argument("--n-valid", type=int, default=1600)
    p.add_argument("--n-test", type=int, default=4000)
    p.add_argument("--runs", type=int, default=1)
    p.add_argument("--test-seed", type=int, default=53467347)
    p.add_argument("--verbose", action="store_true")
    p.add_argument("--no-csv", action="store_true")
    p.add_argument("--audit-original", action="store_true",
                   help="only measure Dataset 3.4's realised activation, no training")
    args = p.parse_args()

    device = get_device()
    strict = not args.no_strict

    if args.mode == "per-object":
        tr_lo, tr_hi = args.train_area
        te_lo, te_hi = args.test_area
        train_band_fn = lambda c: (tr_lo * c, tr_hi * c)
        test_band_fn = lambda c: (te_lo * c, te_hi * c)
        train_pool = pool_for(range(args.train_sizes[0], args.train_sizes[1] + 1))
        test_pool = pool_for(range(args.test_sizes[0], args.test_sizes[1] + 1))
        band_desc = (f"per-object area  train {tr_lo:.0f}-{tr_hi:.0f}  test {te_lo:.0f}-{te_hi:.0f}"
                     f"   (total band scales with count)")
        same_pool = args.train_sizes == args.test_sizes
        pool_desc = (f"pools  train {args.train_sizes[0]}x{args.train_sizes[0]}"
                     f"-{args.train_sizes[1]}x{args.train_sizes[1]}   "
                     f"test {args.test_sizes[0]}x{args.test_sizes[0]}"
                     f"-{args.test_sizes[1]}x{args.test_sizes[1]}"
                     f"{'   (identical, so the manipulation is activation only)' if same_pool else ''}")
    else:
        train_band, test_band = tuple(args.train_band), tuple(args.test_band)
        train_band_fn = lambda c: train_band
        test_band_fn = lambda c: test_band
        train_pool = test_pool = SHAPE_POOL
        band_desc = f"absolute  train {train_band}  test {test_band}"
        pool_desc = "pools  full 1x1-10x10 for both splits"

    if args.audit_original:
        print("=" * 78)
        print("AUDIT: Dataset 3.4 (Size-Independent) as configured, no training")
        print("=" * 78)
        print("\n  generating (no training will run, band NOT enforced so this shows")
        print("  exactly what the real pipeline produces):")
        _, tr = build_split(lambda c: (0, 250), args.n_train, None, True,
                            "3.4 train", SHAPE_POOL, strict=False)
        _, te = build_split(lambda c: (64, 150), args.n_test, args.test_seed, False,
                            "3.4 test", SHAPE_POOL, strict=False)
        report_split("train  (3.4 as configured)", lambda c: (0, 250), tr)
        report_split("test   (3.4 as configured)", lambda c: (64, 150), te)
        print("\nRead the 'mean act' column against count. If mean activation is flat "
              "across counts in the test split but rises with count in the train split, "
              "the two splits present different joint distributions even though the test "
              "interval sits inside the training interval.")
        return

    print("=" * 78)
    print(f"ACTIVATION BAND PROBE   model={args.model}   device={device}")
    print(f"  {band_desc}")
    print(f"  {pool_desc}")
    print(f"  validation band follows the {args.valid_band} split")
    print(f"  band enforcement: {'STRICT' if strict else 'OFF (samples may drift out of band)'}")
    print("=" * 78)

    print("\n  total activation band per count:")
    print(f"    {'count':>5} {'train':>16} {'shifted test':>16} {'disjoint':>10}")
    for c in range(MIN_SHAPES, MAX_SHAPES + 1):
        a, b = train_band_fn(c), test_band_fn(c)
        print(f"    {c:>5} {f'{a[0]:.0f}-{a[1]:.0f}':>16} {f'{b[0]:.0f}-{b[1]:.0f}':>16} "
              f"{'yes' if a[1] < b[0] else 'NO (overlap)':>10}")
    if any(train_band_fn(c)[1] >= test_band_fn(c)[0] for c in range(MIN_SHAPES, MAX_SHAPES + 1)):
        print("\n  WARNING: the bands overlap at one or more counts, so the test set is not "
              "\n  outside the training distribution at those counts.")

    if args.mode == "per-object" and args.train_sizes != args.test_sizes:
        print("\n  WARNING: the two splits use different shape pools, so the test set "
              "introduces\n  object sizes absent from training. That is a Geometric Scale "
              "manipulation on top\n  of the activation one, and the two effects cannot be "
              "separated in the result.")

    summary = []
    for run in range(args.runs):
        print(f"\n--- run {run + 1} of {args.runs} " + "-" * 46)

        print("\n  generating data (rejection sampling, so accept rate varies by count):")
        gen_started = time.time()
        vfn, vpool = ((train_band_fn, train_pool) if args.valid_band == "train"
                      else (test_band_fn, test_pool))
        try:
            train_set, train_raw = build_split(
                train_band_fn, args.n_train, None, True, "train", train_pool, strict)
            valid_set, valid_raw = build_split(
                vfn, args.n_valid, None, False, "valid", vpool, strict)
            shifted_set, shifted_raw = build_split(
                test_band_fn, args.n_test, args.test_seed, False, "test shifted", test_pool, strict)
            control_set, control_raw = build_split(
                train_band_fn, args.n_test, args.test_seed + 1, False, "test control",
                train_pool, strict)
        except BandUnreachable as exc:
            print(exc)
            sys.exit(1)
        print(f"  data ready in {_hms(time.time() - gen_started)}")

        if run == 0:
            print("\nRealised activation per split (requested vs delivered):")
            _, tr_sizes = report_split("train        ", train_band_fn, train_raw)
            report_split("valid        ", vfn, valid_raw, census=False)
            _, sh_sizes = report_split("test SHIFTED ", test_band_fn, shifted_raw)
            report_split("test CONTROL ", train_band_fn, control_raw, census=False)

            novel = sorted(sh_sizes - tr_sizes)
            print("\n  shape-size check:")
            if novel:
                print(f"    NOVEL sizes in the shifted test set, absent from training: {novel}")
                print("    The result below therefore mixes object novelty with the "
                      "activation shift.")
            else:
                print("    No shape size appears at test that is absent from training. "
                      "The manipulation\n    is the activation statistics alone, which is "
                      "what this probe is meant to isolate.")
            print(f"    train mean object area {np.mean([np.sum(s['image']) / s['num_shapes'] for s in train_raw.values()]):.1f}"
                  f"   shifted mean object area {np.mean([np.sum(s['image']) / s['num_shapes'] for s in shifted_raw.values()]):.1f}")

        mk = lambda ds, sh: DataLoader(ds, batch_size=args.batch_size, shuffle=sh,
                                       drop_last=sh, pin_memory=False)
        print("\n  training:")
        model, best_valid, best_epoch = train_once(
            args.model,
            (mk(train_set, True), mk(valid_set, False)),
            args.epochs, args.lr, device, args.verbose,
        )
        print(f"  best validation accuracy {best_valid:.2f}% at epoch {best_epoch + 1}")

        ctrl_m, ctrl_pc = evaluate(model, mk(control_set, False), device, label="control")
        shift_m, shift_pc = evaluate(model, mk(shifted_set, False), device, label="shifted")
        summary.append((ctrl_m, shift_m, ctrl_pc, shift_pc))

        print(f"\n  {'metric':<16} {'CONTROL (train band)':>22} {'SHIFTED (test band)':>22}")
        print("  " + "-" * 62)
        for key, label in [("accuracy", "exact accuracy %"), ("weber_15", "Weber 15% %"),
                           ("weber_10", "Weber 10% %"), ("mae", "MAE"),
                           ("bias", "mean signed bias"), ("sd_err", "SD of errors")]:
            print(f"  {label:<16} {ctrl_m[key]:>22.3f} {shift_m[key]:>22.3f}")

        print(f"\n  per-count exact accuracy %")
        print(f"  {'count':>5} {'CONTROL':>10} {'SHIFTED':>10} {'ctrl pred':>10} {'shift pred':>11}")
        for c in sorted(set(ctrl_pc) | set(shift_pc)):
            a = ctrl_pc.get(c, {}); b = shift_pc.get(c, {})
            print(f"  {c:>5} {a.get('accuracy', float('nan')):>10.2f} "
                  f"{b.get('accuracy', float('nan')):>10.2f} "
                  f"{a.get('mean_pred', float('nan')):>10.2f} "
                  f"{b.get('mean_pred', float('nan')):>11.2f}")

    if args.runs > 1:
        print("\n" + "=" * 78)
        print(f"ACROSS {args.runs} RUNS   mean (sd)")
        print("=" * 78)
        for key, label in [("accuracy", "exact accuracy %"), ("weber_15", "Weber 15% %"),
                           ("mae", "MAE"), ("bias", "mean signed bias")]:
            c = np.array([s[0][key] for s in summary])
            s_ = np.array([s[1][key] for s in summary])
            print(f"  {label:<18} control {c.mean():8.3f} ({c.std():.3f})   "
                  f"shifted {s_.mean():8.3f} ({s_.std():.3f})")

    if not args.no_csv:
        out = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           "activation_band_probe_results.csv")
        with open(out, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["run", "split", "count", "n", "accuracy", "mean_pred", "bias"])
            for i, (_, _, cpc, spc) in enumerate(summary):
                for split, pc in [("control", cpc), ("shifted", spc)]:
                    for c, v in sorted(pc.items()):
                        w.writerow([i + 1, split, c, v["n"],
                                    f"{v['accuracy']:.4f}", f"{v['mean_pred']:.4f}",
                                    f"{v['bias']:.4f}"])
        print(f"\nper-count results written to {out}")


if __name__ == "__main__":
    main()
