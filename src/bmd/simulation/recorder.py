
import os
import torch


from ..utils.utils import resolve_experiments_path
from ..utils.io import load_json, save_json, write_jsonl

from typing import Dict, List, Any
    

from ..schemas.record_schemas import record_types
from ..schemas.model_schemas import checkpoint_types

class Recorder:
    def __init__(self, exp: int, sub_exp: int, model_id: str, simulation_number: int = None):
        
        self.exp = exp
        self.sub_exp = sub_exp
        self.model_id = model_id
        
        self.records_path = resolve_experiments_path(
            f'exp{self.exp}',
            f'exp{self.exp}-{self.sub_exp}',
            f'{self.model_id}'
        )

        # Initialize the simulation log
        self.simulations_log_path = os.path.join(self.records_path, 'simulations_log.json')
        if not os.path.exists(self.simulations_log_path):

            # Create directories if they do not exist
            if not os.path.exists(self.records_path):
                os.makedirs(self.records_path, exist_ok=True)

            print(f'Creating simulations log at {self.simulations_log_path}...')
            print(f"No previous simulations found, starting fresh at simulation number 1.")
            self.simulation_number = 1
            
            save_json(self.simulations_log_path, [{
                'simulation_number': self.simulation_number,
                'training_completed': False,
                'evaluation_completed': False
            }])

        elif simulation_number is not None:
            print(f"Setting simulation number to {simulation_number} as provided.")
            self.simulation_number = simulation_number

        else:
            print(f'Loading simulations log from {self.simulations_log_path}...')
            log_data = load_json(self.simulations_log_path)

            simulation_numbers: List[int] = []
            for entry in log_data:
                simulation_numbers.append(entry.get('simulation_number', 1))

            self.simulation_number =  simulation_numbers[-1] + 1 # Creating a new simulation, so incrementing the number
            
            log_data = load_json(self.simulations_log_path)
            log_data.append({
                'simulation_number': self.simulation_number,
                'training_completed': False,
                'evaluation_completed': False
            })
            save_json(self.simulations_log_path, log_data)
            print(f"Previous simulations found, starting a new simulation at number {self.simulation_number}.")

        # Create directories for checkpoints, plots, and results
        self.checkpoint_path = os.path.join(self.records_path, 'checkpoints', f'sim_{self.simulation_number}')
        if not os.path.exists(self.checkpoint_path):
            os.makedirs(self.checkpoint_path, exist_ok=True)

        self.plot_path = os.path.join(self.records_path, 'plots', f'sim_{self.simulation_number}')
        if not os.path.exists(self.plot_path):
            os.makedirs(self.plot_path, exist_ok=True)

        self.simulation_path = os.path.join(self.records_path, 'results', f'sim_{self.simulation_number}')
        if not os.path.exists(self.simulation_path):
            os.makedirs(self.simulation_path, exist_ok=True)


    def training_completed(self):
        log_data = load_json(self.simulations_log_path)
        for entry in log_data:
            if entry['simulation_number'] == self.simulation_number:
                print(f"Marking simulation {self.simulation_number} as completed in the log.")
                entry['training_completed'] = True
                break
        save_json(self.simulations_log_path, log_data)

    def evaluation_completed(self):
        log_data = load_json(self.simulations_log_path)
        for entry in log_data:
            if entry['simulation_number'] == self.simulation_number:
                print(f"Marking simulation {self.simulation_number} as evaluated in the log.")
                entry['evaluation_completed'] = True
                break
        save_json(self.simulations_log_path, log_data)

    def record_update_step(self, data, record_type: str = record_types):
        self.record_path = os.path.join(
            self.simulation_path,
            f'{record_type}_simulation_{self.simulation_number}.jsonl'
        )
        if not os.path.exists(self.record_path):
            os.makedirs(os.path.dirname(self.record_path), exist_ok=True)

        write_jsonl(self.record_path, data.dict())

    def get_checkpoint_path(self, checkpoint_type: checkpoint_types = 'last', load_from: dict = None) -> str:
        """
        Get the path to the checkpoint file.
        """

        if load_from is None:
            exp = self.exp
            sub_exp = self.sub_exp
            sim_num = self.simulation_number
        else:
            # This is used when loading from a specific experiment
            if isinstance(load_from, dict):
                exp = load_from.get('exp', self.exp)
                sub_exp = load_from.get('sub_exp', self.sub_exp)
                sim_num = load_from.get('simulation_number', self.simulation_number)
            else:
                raise ValueError("load_from must be a dictionary with 'exp', 'sub_exp', and 'simulation_number' keys.")

        load_from_path = resolve_experiments_path(
            f'exp{exp}',
            f'exp{exp}-{sub_exp}',
            f'{self.model_id}'
        )

        checkpoint_path = os.path.join(load_from_path, 'checkpoints', f'sim_{sim_num}',)

        if checkpoint_type == 'best':
            return os.path.join(checkpoint_path, 'best.pt')
        elif checkpoint_type == 'last':
            return os.path.join(checkpoint_path, 'last.pt')
        else:
            raise ValueError(f"Invalid checkpoint type: {checkpoint_type}. Use 'best' or 'last'.")
            

    def save_checkpoint(self, checkpoint: dict, checkpoint_type: checkpoint_types = 'last'):
        torch.save(checkpoint, self.get_checkpoint_path(checkpoint_type))