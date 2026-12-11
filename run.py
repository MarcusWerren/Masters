"""Train and evaluate the models for experiments 1 to 5.

Examples (from the repository root):
    uv run python run.py --exp 1 --sub_exp -1          # every sub-experiment of experiment 1
    uv run python run.py --exp 2 --sub_exp 3           # one sub-experiment
    uv run python run.py --exp 1 --sub_exp 1 --test    # quick check: one run, two epochs
    uv run python run.py --exp 5 --sub_exp -1 --num_simulations 10   # transfer evaluation

Results are written to results/exp{E}/exp{E}-{S}/{MODEL}/.
"""
import sys
import argparse
from src.bmd.experiments.experiment import run_experiment
from src.bmd.experiments import experiment_5
from src.bmd.config.experiments import load_experiment_config

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Train and evaluate the models for one experiment.')
    parser.add_argument('--exp', type=int, default=1, required=True, help='Experiment number to run.')
    parser.add_argument('--sub_exp', type=int, default=1, required=True, help='Sub experiment number to run. -1 for all sub experiments.')
    parser.add_argument('--num_simulations', type=int, default=5, help='Number of runs per model to load (experiment 5 only).')
    parser.add_argument('--test', action='store_true', help='Run in test mode.')
    parser.add_argument('--verbose', action='store_true', help='Run in verbose mode.')

    if parser.parse_args().exp <= 4:

        experimental_configs = load_experiment_config(experiment_number=parser.parse_args().exp, sub_experiment=parser.parse_args().sub_exp)

        for config in experimental_configs.get_configs():
            print(f"Running {config.experiment_name} with sub-experiment {config.sub_experiment}")
            run_experiment(
                experiment_config=config,
                test=parser.parse_args().test,
                verbose=parser.parse_args().verbose
            )
    elif parser.parse_args().exp == 5:
        experiment_5.run_experiment(
            EXP=parser.parse_args().sub_exp,
            num_simulations=parser.parse_args().num_simulations,
            test=parser.parse_args().test
        )
    else:
        print("Experiment number must be between 1 and 5.")
