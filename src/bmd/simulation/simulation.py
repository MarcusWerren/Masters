import json
from IPython.display import display, clear_output

import torch
import torch.nn as nn
import torch.optim as optim

from ..quangrid import Dataset_1_Loader, Dataset_2_Loader, Dataset_3_Loader, Dataset_4_Loader
from ..models import ModelLoader
from .recorder import Recorder
from .trainer import Trainer
from ..utils.utils import get_device


class Simulation:
    def __init__(
        self,
        experiment_config,
        model_id,
        model_config=None,
        device=get_device()
    ):
        self.experiment_config = experiment_config
        if experiment_config.experiment == 1:
            self.data_loader = Dataset_1_Loader(sub_experiment=experiment_config.sub_experiment)
        elif experiment_config.experiment == 2:
            self.data_loader = Dataset_2_Loader(sub_experiment=experiment_config.sub_experiment)
        elif experiment_config.experiment == 3:
            self.data_loader = Dataset_3_Loader(sub_experiment=experiment_config.sub_experiment)
        elif experiment_config.experiment == 4:
            self.data_loader = Dataset_4_Loader(sub_experiment=experiment_config.sub_experiment)
        else:
            raise ValueError("Invalid dataset number. Please choose between 1 and 4.")

        # Model ID and configuration
        self.model_id = model_id

        # Loaders for training, validation, and testing
        self.train_loader, self.valid_loader, self.test_loader = self.data_loader.get_dataloaders(batch_size=experiment_config.simulation_config.batch_size)

        self.device = device

        self.model_config = model_config if model_config else None
        self.model_loader = ModelLoader(
            model_id=self.model_id,
            model_config=self.model_config,
            device=self.device
        )
    
    def _set_up_simulation(self, simulation_number=None):
        print(f"Setting up new simulation...")
        model = self.model_loader.load_untrained_model(device=self.device)

        # Define loss function and optimizer
        criterion = nn.MSELoss(reduction='mean').to(self.device)
        # criterion = nn.SmoothL1Loss(reduction='mean').to(self.device)

        optimizer = optim.Adam(
            model.parameters(),
            lr=self.experiment_config.simulation_config.learning_rate
        )

        recorder = Recorder(
            exp=self.experiment_config.experiment,
            sub_exp=self.experiment_config.sub_experiment,
            model_id=model.model_id,
            simulation_number=simulation_number
        )

        trainer = Trainer(
            model=model,
            criterion=criterion,
            optimizer=optimizer,
            recorder=recorder,
            model_loader=self.model_loader,
            device=self.device,
            save_model=True,
        )

        return model, trainer, recorder

    def _run_training(self, trainer, recorder, verbose=False, test=False):

        if test:
            num_epochs = 2
        else:
            num_epochs = self.experiment_config.simulation_config.num_epochs
        
        # Train with early stopping
        history = trainer.train(
            train_loader=self.train_loader,
            val_loader=self.valid_loader,
            num_epochs=num_epochs,
            patience=self.experiment_config.simulation_config.early_stopping_patience,
            checkpoint_freq=10,  # Save checkpoint every 10 epochs
            verbose=verbose
        )

    def _run_evaluation(self, trainer, load_from=None, verbose=False, test=False):
        print(f"Running evaluation for model {self.model_id}")

        # Evaluate on test set and get predictions
        test_results = trainer.evaluate(
            data_loader=self.test_loader,
            checkpoint_type='best',
            load_from=load_from
        )

        print(f"Test accuracy: {test_results['accuracy']:.2f}%")
        print(f"Test MAE: {test_results['mae']:.4f}")

    def run(self, verbose=False, test=False):

        print("=" * 50)
        print(f"Running simulation for model {self.model_id}")
        print("=" * 50)

        if test:
            simulation_number = 999
        else:
            simulation_number = None

        # Set up the model, trainer, and recorder
        _, trainer, recorder = self._set_up_simulation(simulation_number=simulation_number)

        # Save the experimental configuration
        self._run_training(trainer, recorder, verbose=verbose, test=test)

        # Save the model configuration
        self._run_evaluation(trainer, verbose=verbose, test=test)

        if not verbose:
            clear_output(wait=True)

