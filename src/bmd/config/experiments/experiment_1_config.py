from pydantic import BaseModel, Field

from .base_experiment_config import ExperimentConfig


class Experiment_1_1_Config(ExperimentConfig):
    """
    Configuration for Experiment 1, Sub-experiment 1.
    """
    experiment_name: str = "Experiment 1 - Sub-experiment 1"
    experiment: int = 1
    sub_experiment: int = 1

class Experiment_1_2_Config(ExperimentConfig):
    """
    Configuration for Experiment 1, Sub-experiment 2.
    """
    experiment_name: str = "Experiment 1 - Sub-experiment 2"
    experiment: int = 1
    sub_experiment: int = 2

class Experiment_1_3_Config(ExperimentConfig):
    """
    Configuration for Experiment 1, Sub-experiment 3.
    """
    experiment_name: str = "Experiment 1 - Sub-experiment 3"
    experiment: int = 1
    sub_experiment: int = 3

class Experiment_1_4_Config(ExperimentConfig):
    """
    Configuration for Experiment 1, Sub-experiment 4.
    """
    experiment_name: str = "Experiment 1 - Sub-experiment 4"
    experiment: int = 1
    sub_experiment: int = 4


class Experiment_1_5_Config(ExperimentConfig):
    """
    Configuration for Experiment 1, Sub-experiment 5.
    """
    experiment_name: str = "Experiment 1 - Sub-experiment 5"
    experiment: int = 1
    sub_experiment: int = 5

class Experiment_1_ConfigLoader():
    """
    Loader for Experiment 1 configurations.
    """
    def __init__(self, sub_experiment: int):
        if sub_experiment not in [-1, 1, 2, 3, 4, 5]:
            raise ValueError("Sub-experiment must be between 1 and 5.")
        
        if sub_experiment == -1: # Load all configurations
            self.configs = [
                Experiment_1_1_Config(),
                Experiment_1_2_Config(),
                Experiment_1_3_Config(),
                Experiment_1_4_Config(),
                Experiment_1_5_Config()
            ]
        else:  # Load specific sub-experiment configuration
            config_class = globals().get(f'Experiment_1_{sub_experiment}_Config')
            
            if config_class is None:
                raise ValueError(f"Configuration class for sub_experiment {sub_experiment} not found.")
            
            self.configs = [config_class()]

    def get_configs(self):
        """
        Get the configuration for the specified sub-experiment.

        :return: An instance of the configuration class.
        """
        return self.config if hasattr(self, 'config') else self.configs