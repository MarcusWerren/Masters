from pydantic import BaseModel, Field

from .base_experiment_config import ExperimentConfig


class Experiment_2_0_Config(ExperimentConfig):
    """
    Configuration for Experiment 2, Sub-experiment 0.
    """
    experiment_name: str = "Experiment 2 - Sub-experiment 0"
    experiment: int = 2
    sub_experiment: int = 0

class Experiment_2_1_Config(ExperimentConfig):
    """
    Configuration for Experiment 2, Sub-experiment 1.
    """
    experiment_name: str = "Experiment 2 - Sub-experiment 1"
    experiment: int = 2
    sub_experiment: int = 1

class Experiment_2_2_Config(ExperimentConfig):
    """
    Configuration for Experiment 2, Sub-experiment 2.
    """
    experiment_name: str = "Experiment 2 - Sub-experiment 2"
    experiment: int = 2
    sub_experiment: int = 2

class Experiment_2_3_Config(ExperimentConfig):
    """
    Configuration for Experiment 2, Sub-experiment 3.
    """
    experiment_name: str = "Experiment 2 - Sub-experiment 3"
    experiment: int = 2
    sub_experiment: int = 3

class Experiment_2_4_Config(ExperimentConfig):
    """
    Configuration for Experiment 2, Sub-experiment 4.
    """
    experiment_name: str = "Experiment 2 - Sub-experiment 4"
    experiment: int = 2
    sub_experiment: int = 4

class Experiment_2_5_Config(ExperimentConfig):
    """
    Configuration for Experiment 2, Sub-experiment 5.
    """
    experiment_name: str = "Experiment 2 - Sub-experiment 5"
    experiment: int = 2
    sub_experiment: int = 5

class Experiment_2_6_Config(ExperimentConfig):
    """
    Configuration for Experiment 2, Sub-experiment 6.
    """
    experiment_name: str = "Experiment 2 - Sub-experiment 6"
    experiment: int = 2
    sub_experiment: int = 6

class Experiment_2_7_Config(ExperimentConfig):
    """
    Configuration for Experiment 2, Sub-experiment 7.
    """
    experiment_name: str = "Experiment 2 - Sub-experiment 7"
    experiment: int = 2
    sub_experiment: int = 7

class Experiment_2_8_Config(ExperimentConfig):
    """
    Configuration for Experiment 2, Sub-experiment 8.
    """
    experiment_name: str = "Experiment 2 - Sub-experiment 8"
    experiment: int = 2
    sub_experiment: int = 8



class Experiment_2_ConfigLoader():
    """
    Loader for Experiment 2 configurations.
    """
    def __init__(self, sub_experiment: int):
        if sub_experiment not in [-1, 0, 1, 2, 3, 4, 5, 6, 7, 8]:
            raise ValueError("Sub-experiment must be between 0 and 8.")

        if sub_experiment == -1:  # Load all configurations
            self.configs = [
                Experiment_2_0_Config(),
                Experiment_2_1_Config(),
                Experiment_2_2_Config(),
                Experiment_2_3_Config(),
                Experiment_2_4_Config(),
                Experiment_2_5_Config(),
                Experiment_2_6_Config(),
                Experiment_2_7_Config(),
                Experiment_2_8_Config()
            ]
        else:  # Load specific sub-experiment configuration
            config_class = globals().get(f'Experiment_2_{sub_experiment}_Config')
            if config_class is None:
                raise ValueError(f"Configuration class for sub_experiment {sub_experiment} not found.")
            self.config = config_class()

    def get_configs(self):
        """
        Get the configuration for the specified sub-experiment.

        :return: An instance of the configuration class.
        """
        return self.config if hasattr(self, 'config') else self.configs