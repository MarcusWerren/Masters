# Misc imports
from dataclasses import asdict
import os
from typing import Literal
import torch

# Local imports
from ..utils.utils import resolve_experiments_path, get_device

from ..schemas.model_schemas import (
    LoadCheckpointSchema,
    SaveCheckpointSchema,
    CheckpointSchema,
    checkpoint_types
)

from .mlp import FFNN
from .cnn import SW_CNN, CW_CNN
from .lstm import CNN_LSTM, CNN_tsaLSTM
from .attention import MiniViT

from ..config.model_configs import (
    FFNNConfig,
    SW_CNNConfig,
    CW_CNNConfig,
    CNN_LSTMConfig,
    CNN_tsaLSTMConfig,
    MiniViTConfig,
)


class ModelLoader:
    def __init__(self, model_id: str, model_config=None, device=get_device()):
        self.model_id = model_id

        assert model_id in [
            'FFNN',
            'SW_CNN',
            'CW_CNN',
            'CNN_LSTM',
            'CNN_tsaLSTM',
            'MiniViT'
        ], f"Model {model_id} is not supported."

        if not model_config:
            if model_id == 'FFNN':
                self.model_config = FFNNConfig
            elif model_id == 'SW_CNN':
                self.model_config = SW_CNNConfig
            elif model_id == 'CW_CNN':
                self.model_config = CW_CNNConfig
            elif model_id == 'CNN_LSTM':
                self.model_config = CNN_LSTMConfig
            elif model_id == 'CNN_tsaLSTM':
                self.model_config = CNN_tsaLSTMConfig
            elif model_id == 'MiniViT':
                self.model_config = MiniViTConfig
            else:
                raise ValueError(f"Model {model_id} is not supported.")
        else:
            self.model_config = model_config

    def get_model_config(self):
        """
        Get the model configuration.
        """
        return self.model_config()

    def load_optimizer(self, model, learning_rate: float = 0.001):
        pass

    def load_loss_function(self, loss_function: str = 'mean_squared_error'):
        """
        Load the loss function for the model.
        """
        if loss_function == 'mean_squared_error':
            return torch.nn.MSELoss(reduction='mean')
        elif loss_function == 'smooth_l1_loss':
            return torch.nn.SmoothL1Loss(reduction='mean')
        else:
            raise ValueError(f"Loss function {loss_function} is not supported.")

    def get_checkpoint_path(self, exp: int = None, sub_exp: int = None, sim_num: int = None, checkpoint_type: checkpoint_types = 'last') -> str:
        """
        Get the path to the checkpoint file.
        """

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
            


    def save_model(self, checkpoint: CheckpointSchema, save_to: SaveCheckpointSchema, checkpoint_type: str = 'best'):
        """
        Save the model checkpoint.
        """
        checkpoint_path = self.get_checkpoint_path(
            exp=save_to.exp,
            sub_exp=save_to.sub_exp,
            sim_num=save_to.sim_num,
            checkpoint_type=checkpoint_type
        )
        # CheckpointSchema(**{
        #     'model_id': self.model_id,
        #     'model_state_dict': model.state_dict(),
        #     'model_configuration': asdict(self.model_config()),
        #     'optimizer_state_dict': optimizer.state_dict(),
        #     'epoch': epoch,
        #     'metrics': metrics,
        #     'exp': save_to.exp,
        #     'sub_exp': save_to.sub_exp,
        #     'sim_num': save_to.sim_num,
        #     'checkpoint_type': checkpoint_type
        # }
        torch.save(checkpoint.model_dump(), checkpoint_path)

    def load_checkpoint(self, model, load_from: LoadCheckpointSchema, checkpoint_type: str = 'best', device=get_device()):
        """Load model checkpoint and return the epoch number."""

        checkpoint_path = self.get_checkpoint_path(
            exp=load_from.exp,
            sub_exp=load_from.sub_exp,
            sim_num=load_from.sim_num,
            checkpoint_type=checkpoint_type
        )

        print(f"Loading checkpoint from {checkpoint_path}...")

        checkpoint = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        
        return checkpoint

    def load_untrained_model(self, device: str = get_device()):
        if self.model_id == 'FFNN':
            model = FFNN(
                **self.model_config().__dict__,
            )

        elif self.model_id == 'SW_CNN':
            model = SW_CNN(
                **self.model_config().__dict__,
            )

        elif self.model_id == 'CW_CNN':
            model = CW_CNN(
                **self.model_config().__dict__,
            )

        elif self.model_id == 'CNN_LSTM':
            model = CNN_LSTM(
                **self.model_config().__dict__,
            )

        elif self.model_id == 'CNN_tsaLSTM':
            model = CNN_tsaLSTM(
                **self.model_config().__dict__,
            )

        elif self.model_id == 'MiniViT':
            model = MiniViT(
                **self.model_config().__dict__,
            )

        else:
            raise ValueError(f"Model {self.model_id} is not supported.")

        model.to(device)
        return model

    def load_trained_model(self, load_from: LoadCheckpointSchema, model=None, device=get_device()):
        """Load a trained model and return the model and the epoch number."""

        if model is None:
            model = self.load_untrained_model(device=device)

        _ = self.load_checkpoint(model, load_from=load_from, device=device)

        return model

    def load_best_model_from_simulations(
        self,
        exp: int,
        sub_exp: int,
        num_simulations: int = 10,
        metric_key: Literal['loss', 'accuracy', 'mae'] = 'loss',
        lower_is_better: bool = True,
        device: str = get_device()
    ):
        """
        Load all simulation checkpoints for a given exp.sub_exp pair and return
        the model with the best performance across all simulations.

        Args:
            exp: Experiment number.
            sub_exp: Sub-experiment number.
            num_simulations: Number of simulations to search (default 10).
            metric_key: The key in the metrics dict to compare (default 'val_loss').
            lower_is_better: If True, lower metric is better (default True).
            device: Device to load the model onto.

        Returns:
            A tuple of (best_model, best_checkpoint, best_sim_num).
        """
        best_metric = float('inf') if lower_is_better else float('-inf')
        best_checkpoint = None
        best_sim_num = None

        for sim_num in range(1, num_simulations + 1):
            checkpoint_path = self.get_checkpoint_path(
                exp=exp, sub_exp=sub_exp, sim_num=sim_num, checkpoint_type='best'
            )

            if not os.path.exists(checkpoint_path):
                print(f"Checkpoint not found for sim {sim_num}, skipping: {checkpoint_path}")
                continue

            checkpoint = torch.load(checkpoint_path, map_location=device)
            metric_value = checkpoint['metrics'].get(metric_key)

            print(f"Sim {sim_num}: {metric_key}={metric_value}")

            if metric_value is None:
                print(f"Metric '{metric_key}' not found in sim {sim_num}, skipping.")
                continue

            is_better = (metric_value < best_metric) if lower_is_better else (metric_value > best_metric)
            if is_better:
                best_metric = metric_value
                best_checkpoint = checkpoint
                best_sim_num = sim_num

        if best_checkpoint is None:
            raise FileNotFoundError(
                f"No valid checkpoints found for exp={exp}, sub_exp={sub_exp}."
            )

        print(f"Best simulation: sim_{best_sim_num} with {metric_key}={best_metric}")

        model = self.load_untrained_model(device=device)
        model.load_state_dict(best_checkpoint['model_state_dict'])

        return model, best_checkpoint, best_sim_num


