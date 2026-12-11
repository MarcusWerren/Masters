from pydantic import BaseModel, Field

from .base_experiment_config import ExperimentConfig


class Experiment_4_1_Config(ExperimentConfig):
    """
    Configuration for Experiment 4, Sub-experiment 1.
    """
    experiment_name: str = "Experiment 4 - Sub-experiment 1"
    experiment: int = 4
    sub_experiment: int = 1

class Experiment_4_2_Config(ExperimentConfig):
    """
    Configuration for Experiment 4, Sub-experiment 2.
    """
    experiment_name: str = "Experiment 4 - Sub-experiment 2"
    experiment: int = 4
    sub_experiment: int = 2

class Experiment_4_3_Config(ExperimentConfig):
    """
    Configuration for Experiment 4, Sub-experiment 3.
    """
    experiment_name: str = "Experiment 4 - Sub-experiment 3"
    experiment: int = 4
    sub_experiment: int = 3

class Experiment_4_4_Config(ExperimentConfig):
    """
    Configuration for Experiment 4, Sub-experiment 4.
    """
    experiment_name: str = "Experiment 4 - Sub-experiment 4"
    experiment: int = 4
    sub_experiment: int = 4


class Experiment_4_ConfigLoader():
    """
    Loader for Experiment 4 configurations.
    """
    def __init__(self, sub_experiment: int):
        if sub_experiment not in [-1, 1, 2, 3, 4]:
            raise ValueError("Sub-experiment must be between 1 and 4.")
        
        if sub_experiment == -1:  # Load all configurations
            self.configs = [
                Experiment_4_1_Config(),
                Experiment_4_2_Config(),
                Experiment_4_3_Config(),
                Experiment_4_4_Config()
            ]
        else:  # Load specific sub-experiment configuration
            config_class = globals().get(f'Experiment_4_{sub_experiment}_Config')
            if config_class is None:
                raise ValueError(f"Configuration class for sub_experiment {sub_experiment} not found.")
            self.config = config_class()
    
    def get_configs(self):
        """
        Get the configurations for the specified sub-experiment.
        
        :return: A list of configuration instances or a single configuration instance.
        """
        return self.configs if hasattr(self, 'configs') else self.config