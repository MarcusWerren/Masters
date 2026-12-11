from ..utils.utils import get_device
from ..simulation import Simulation
from ..config.experiments import load_experiment_config

DEVICE = get_device()

def run_experiment(experiment_config, test: bool = False, verbose: bool = False):

    for model_id in experiment_config.get_model_ids():
        sim = Simulation(
            experiment_config=experiment_config,
            model_id=model_id,
            device=DEVICE
        )

        if not test:
            num_simulations = experiment_config.simulation_config.num_simulations
        else:
            num_simulations = 1

        for i in range(num_simulations):
            print("=" * 150)
            print(f'Simulation {i + 1}/{num_simulations}')
            print("=" * 150)
            sim.run(
                verbose=verbose,
                test=test
            )

if __name__ == "__main__":
    
    # take in args when I run the script
    import argparse

    parser = argparse.ArgumentParser(description='Run the simulation for the synthetic dataset.')
    parser.add_argument('--exp', type=int, default=1, required=True, help='Experiment number to run.')
    parser.add_argument('--sub_exp', type=int, default=1, required=True, help='Sub experiment number to run. -1 for all sub experiments.')
    parser.add_argument('--test', action='store_true', help='Run in test mode.')
    parser.add_argument('--verbose', action='store_true', help='Run in verbose mode.')

    experimental_configs = load_experiment_config(experiment_number=parser.parse_args().exp, sub_experiment=parser.parse_args().sub_exp)

    for config in experimental_configs.get_configs():
        print(f"Running {config.experiment_name} with sub-experiment {config.sub_experiment}")
        run_experiment(
            experiment_config=config,
            test=parser.parse_args().test,
            verbose=parser.parse_args().verbose
        )