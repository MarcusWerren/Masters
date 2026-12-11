from pydantic import BaseModel, Field

from .base_experiment_config import ExperimentConfig


class Experiment_5_1_Config(ExperimentConfig):
    """
    Configuration for Experiment 5, Sub-experiment 1.
    """
    experiment_name: str = "Experiment 5 - Sub-experiment 1"
    experiment: int = 5
    sub_experiment: int = 1


class Experiment_5_ConfigLoader():
    """
    Loader for Experiment 5 configurations.
    """
    def __init__(self, sub_experiment: int):
        if sub_experiment not in [-1, 1]:
            raise ValueError("Sub-experiment must be between 1 and 4.")
        
        if sub_experiment == -1:  # Load all configurations
            self.configs = [
                Experiment_5_1_Config()
            ]
        else:  # Load specific sub-experiment configuration
            config_class = globals().get(f'Experiment_5_{sub_experiment}_Config')
            if config_class is None:
                raise ValueError(f"Configuration class for sub_experiment {sub_experiment} not found.")
            self.config = config_class()
    
    def get_configs(self):
        """
        Get the configurations for the specified sub-experiment.
        
        :return: A list of configuration instances or a single configuration instance.
        """
        return self.configs if hasattr(self, 'configs') else self.config