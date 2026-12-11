"""Re-run the out-of-distribution Noise Tolerance instance (experiment 3, sub-experiment 5).

The runs stored in results/exp3/exp3-5 were trained before dataset_3_5_config.py was corrected,
when all three splits carried the noisy transform, so they repeat Dataset 2.5. This script trains
the instance again under the corrected config (clean training and validation, noisy test), with
ten runs per model as in every other instance, and optionally re-runs the cross-dataset transfer
evaluation of the out-of-distribution suite (experiment 5, sub-experiment 3), which loads these
checkpoints.

Run from the repository root:

    uv run python scripts/rerun_noise_tolerance.py --check          # what will happen, nothing is changed
    uv run python scripts/rerun_noise_tolerance.py --smoke          # one batch through every model, nothing saved
    uv run python scripts/rerun_noise_tolerance.py                  # archive old runs, train 6 models x 10 runs
    uv run python scripts/rerun_noise_tolerance.py --transfer       # also redo the exp5-3 transfer matrix
    uv run python scripts/rerun_noise_tolerance.py --summary        # print the new results again

The old runs are moved, never deleted, to results/exp3/exp3-5_archive_allnoisy (and
results/exp5/exp5-3_archive_allnoisy for the transfer matrix).
"""
import argparse
import glob
import json
import os
import shutil
import statistics as st
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # repository root
sys.path.insert(0, ROOT)

from src.bmd.config.experiments import load_experiment_config            # noqa: E402
from src.bmd.quangrid.configs.datasets.dataset_3.dataset_3_5_config import Dataset_3_5_Config  # noqa: E402

NUM_RUNS = 10
RESULTS = os.path.join(ROOT, "results")
EXP3_5 = os.path.join(RESULTS, "exp3", "exp3-5")
EXP3_5_ARCHIVE = os.path.join(RESULTS, "exp3", "exp3-5_archive_allnoisy")
EXP5_3 = os.path.join(RESULTS, "exp5", "exp5-3")
EXP5_3_ARCHIVE = os.path.join(RESULTS, "exp5", "exp5-3_archive_allnoisy")


def check_config():
    cfg = Dataset_3_5_Config()
    t = (cfg.train_set_config.image_properties.transform,
         cfg.valid_set_config.image_properties.transform,
         cfg.test_set_config.image_properties.transform)
    print(f"Dataset 3.5 transforms (train, valid, test): {t}")
    if t != ("standard", "standard", "noisy"):
        sys.exit("Config is not the corrected design (standard, standard, noisy). Stopping.")


def exp_config():
    # The loader returns a single config object (not a list) for one sub-experiment.
    cfg = load_experiment_config(experiment_number=3, sub_experiment=5).get_configs()
    return cfg[0] if isinstance(cfg, list) else cfg


def model_ids():
    return exp_config().get_model_ids()


def completed_runs(model_id):
    log = os.path.join(EXP3_5, model_id, "simulations_log.json")
    if not os.path.exists(log):
        return 0, []
    entries = json.load(open(log))
    done = [e["simulation_number"] for e in entries if e.get("training_completed") and e.get("evaluation_completed")]
    partial = [e["simulation_number"] for e in entries if not (e.get("training_completed") and e.get("evaluation_completed"))]
    return len(done), partial


def set_aside_partial(model_id, partial):
    """Move the folders of interrupted runs to <model>/_incomplete and drop them from the log, so the
    next run reuses their number. Nothing is deleted."""
    base = os.path.join(EXP3_5, model_id)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    for n in partial:
        for kind in ("checkpoints", "plots", "results"):
            src = os.path.join(base, kind, f"sim_{n}")
            if os.path.exists(src):
                dst = os.path.join(base, "_incomplete", f"{kind}_sim_{n}_{stamp}")
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                shutil.move(src, dst)
    log = os.path.join(base, "simulations_log.json")
    entries = [e for e in json.load(open(log)) if e["simulation_number"] not in partial]
    if entries:
        json.dump(entries, open(log, "w"), indent=4)
    else:
        os.remove(log)
    print(f"{model_id}: set aside interrupted run(s) {partial} in {base}/_incomplete")


def archive(src, dst):
    if not os.path.exists(src):
        print(f"Nothing to archive at {src}")
        return
    if os.path.exists(dst):
        sys.exit(f"{dst} already exists. Move it away or delete it before archiving again.")
    shutil.move(src, dst)
    print(f"Archived {src} -> {dst}")


def smoke():
    import torch
    from src.bmd.quangrid import Dataset_3_Loader
    from src.bmd.models import ModelLoader
    from src.bmd.utils.utils import get_device
    device = get_device()
    loaders = Dataset_3_Loader(sub_experiment=5).get_dataloaders(batch_size=32)
    for name, loader in zip(("train", "valid", "test"), loaders):
        x, y = next(iter(loader))
        print(f"{name}: batch {tuple(x.shape)}, pixel std {x.float().std():.3f}, counts {int(y.min())}-{int(y.max())}")
    x, _ = next(iter(loaders[0]))
    for m in model_ids():
        model = ModelLoader(model_id=m, device=device).load_untrained_model(device=device)
        with torch.no_grad():
            out = model(x.to(device))
        print(f"{m}: forward pass ok, output {tuple(out.shape)}")
    print("Smoke test passed. The test batch should have a larger pixel std than train and valid, since only it is noisy.")


def train():
    from src.bmd.experiments.experiment import DEVICE
    from src.bmd.simulation import Simulation
    config = exp_config()
    for m in config.get_model_ids():
        done, partial = completed_runs(m)
        if partial:
            set_aside_partial(m, partial)
            done, _ = completed_runs(m)
        todo = NUM_RUNS - done
        print(f"{m}: {done} runs complete, {max(todo, 0)} to go")
        if todo <= 0:
            continue
        sim = Simulation(experiment_config=config, model_id=m, device=DEVICE)
        for i in range(todo):
            t0 = time.time()
            print("=" * 100 + f"\n{m}: run {done + i + 1}/{NUM_RUNS}\n" + "=" * 100)
            sim.run(verbose=False, test=False)
            print(f"{m}: run finished in {(time.time() - t0) / 60:.1f} min")


def summary(path=EXP3_5, label="new"):
    print(f"\nTest accuracy ({label} runs in {path}), mean and SD over runs, Python rounding as in the dissertation:")
    for m in model_ids():
        accs = []
        for f in sorted(glob.glob(os.path.join(path, m, "results", "sim_*", "test_simulation_*.jsonl"))):
            pairs = [p for line in open(f) for p in json.loads(line)["predictions"]]
            accs.append(100 * sum(round(p) == round(y) for p, y in pairs) / len(pairs))
        if accs:
            sd = st.stdev(accs) if len(accs) > 1 else 0.0
            print(f"  {m:12s} n={len(accs):2d}  {st.mean(accs):6.2f} +/- {sd:5.2f}  (min {min(accs):.2f}, max {max(accs):.2f})")
        else:
            print(f"  {m:12s} no completed runs")


def transfer():
    from src.bmd.experiments import experiment_5
    for m in model_ids():
        done, _ = completed_runs(m)
        if done < NUM_RUNS:
            sys.exit(f"{m} has only {done} completed runs, finish training before the transfer evaluation.")
    archive(EXP5_3, EXP5_3_ARCHIVE)
    experiment_5.run_experiment(EXP=3, num_simulations=NUM_RUNS, test=False)
    print("Transfer matrix for the out-of-distribution suite written to", EXP5_3)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="report the plan and change nothing")
    ap.add_argument("--smoke", action="store_true", help="push one batch through every model, save nothing")
    ap.add_argument("--transfer", action="store_true", help="after training, redo the exp5-3 transfer matrix")
    ap.add_argument("--summary", action="store_true", help="print the results summary and stop")
    a = ap.parse_args()

    check_config()
    if a.check:
        for m in model_ids():
            done, partial = completed_runs(m)
            print(f"  {m:12s} existing complete runs: {done}, unfinished: {partial}")
        print(f"Archive exists: {os.path.exists(EXP3_5_ARCHIVE)}. Training would "
              f"{'continue in' if os.path.exists(EXP3_5_ARCHIVE) else 'archive the old runs and start fresh in'} {EXP3_5}.")
        sys.exit(0)
    if a.smoke:
        smoke(); sys.exit(0)
    if a.summary:
        if os.path.exists(EXP3_5_ARCHIVE):
            summary(EXP3_5_ARCHIVE, "old, all-noisy")
        summary(); sys.exit(0)

    # Archive the old runs once. Later invocations continue the new runs instead.
    if not os.path.exists(EXP3_5_ARCHIVE):
        archive(EXP3_5, EXP3_5_ARCHIVE)
    train()
    summary(EXP3_5_ARCHIVE, "old, all-noisy")
    summary()
    if a.transfer:
        transfer()
