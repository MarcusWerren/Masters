from ..utils.utils import get_device, resolve_results_path
from ..utils.io import save_json, load_json
from ..config.experiments import load_experiment_config
from ..schemas.model_schemas import LoadCheckpointSchema, CheckpointSchema, checkpoint_types
from ..quangrid import Dataset_1_Loader, Dataset_2_Loader, Dataset_3_Loader, Dataset_4_Loader
from ..models import ModelLoader
from ..simulation.evaluator import Evaluator

import os
import torch

import torch.nn as nn
import numpy as np


DEVICE = get_device()

def get_data_loader(exp: int):
    if exp == 1:
        return Dataset_1_Loader
    elif exp == 2:
        return Dataset_2_Loader
    elif exp == 3:
        return Dataset_3_Loader
    elif exp == 4:
        return Dataset_4_Loader
    else:
        raise ValueError(f"Unsupported experiment number: {exp}")

def run_evaluation(EXP: int, num_simulations: int, test: bool):
    exp_configs = load_experiment_config(experiment_number=EXP, sub_experiment=-1)
    num_datasets = len(exp_configs.get_configs())
    model_ids = exp_configs.get_configs()[0].get_model_ids()

    for model_id in model_ids:
        model_results = {}
        accuracies_matrix = np.zeros((num_datasets, num_datasets))

        if EXP != 2:
            dataset_indexes = range(1, num_datasets + 1)
        else:
            dataset_indexes = range(0, num_datasets)

        for dataset_index in dataset_indexes: # load sub-experiment test loader
            data_loader = get_data_loader(EXP)(sub_experiment=dataset_index)

            _, _, test_loader = data_loader.get_dataloaders(batch_size=1024)    

            for model_index in dataset_indexes: # load trained model for each sub-experiment
                print(f"Evaluating Model from Dataset {model_index} on Dataset {dataset_index}...")
                    
                for sim_num in range(1, num_simulations + 1):
                    model = ModelLoader(model_id=model_id).load_trained_model(
                        load_from=LoadCheckpointSchema(
                            exp=EXP, 
                            sub_exp=model_index, 
                            model_id=model_id,
                            sim_num=sim_num,
                            checkpoint_type='best'
                        )
                    )

                    evaluator = Evaluator(
                        criterion=nn.MSELoss(reduction='mean'),
                        device=get_device(),
                        save_results=False,
                    )

                    if not test:
                        result = evaluator.evaluate(
                            model=model,
                            data_loader=test_loader,
                        )
                        result['index_mapping_info'] = {
                            'dataset': dataset_index,
                            'model_trained_on_dataset': model_index,
                            'simulation_number': sim_num
                        }
                        result.pop("raw_predictions")
                        # result.pop("predictions")

                        model_results[f"({dataset_index}, {model_index}, {sim_num})"] = result
                        accuracies_matrix[dataset_index - 1, model_index - 1] += result['accuracy']

        save_json(
            data=model_results,
            file_path=resolve_results_path(
                os.path.join(
                    f"exp{5}/exp{5}-{EXP}",
                    f"{model_id}/results",
                    "model_results.json"
                )
            )
        )

def run_experiment(EXP: int, num_simulations: int, test: bool):
    assert EXP in [-1, 1, 2, 3, 4], "EXP must be between 1 and 4"
    
    if EXP == -1:
        for exp in range(1, 5):  # 1-4
            run_evaluation(exp, num_simulations=num_simulations, test=test)
    else:
        run_evaluation(EXP, num_simulations=num_simulations, test=test)


if __name__ == "__main__":
    
    # take in args when I run the script
    import argparse

    parser = argparse.ArgumentParser(description='Run the simulation for the synthetic dataset.')
    parser.add_argument('--exp', type=int, default=1, required=True, help='Experiment number to run.')
    parser.add_argument('--num_simulations', type=int, default=10, help='Number of simulations to run.')
    parser.add_argument('--test', action='store_true', help='Run in test mode.')
    parser.add_argument('--verbose', action='store_true', help='Run in verbose mode.')

    run_experiment(
        EXP=parser.parse_args().exp,
        num_simulations=parser.parse_args().num_simulations,
        test=parser.parse_args().test
    )