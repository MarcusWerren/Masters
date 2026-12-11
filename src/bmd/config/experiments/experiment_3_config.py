from pydantic import BaseModel, Field

from .base_experiment_config import ExperimentConfig


class Experiment_3_1_Config(ExperimentConfig):
    """
    Configuration for Experiment 3, Sub-experiment 1.
    """
    experiment_name: str = "Experiment 3 - Sub-experiment 1"
    experiment: int = 3
    sub_experiment: int = 1

class Experiment_3_2_Config(ExperimentConfig):
    """
    Configuration for Experiment 3, Sub-experiment 2.
    """
    experiment_name: str = "Experiment 3 - Sub-experiment 2"
    experiment: int = 3
    sub_experiment: int = 2

class Experiment_3_3_Config(ExperimentConfig):
    """
    Configuration for Experiment 3, Sub-experiment 3.
    """
    experiment_name: str = "Experiment 3 - Sub-experiment 3"
    experiment: int = 3
    sub_experiment: int = 3

class Experiment_3_4_Config(ExperimentConfig):
    """
    Configuration for Experiment 3, Sub-experiment 4.
    """
    experiment_name: str = "Experiment 3 - Sub-experiment 4"
    experiment: int = 3
    sub_experiment: int = 4

class Experiment_3_5_Config(ExperimentConfig):
    """
    Configuration for Experiment 3, Sub-experiment 5.
    """
    experiment_name: str = "Experiment 3 - Sub-experiment 5"
    experiment: int = 3
    sub_experiment: int = 5

class Experiment_3_6_Config(ExperimentConfig):
    """
    Configuration for Experiment 3, Sub-experiment 6.
    """
    experiment_name: str = "Experiment 3 - Sub-experiment 6"
    experiment: int = 3
    sub_experiment: int = 6

class Experiment_3_7_Config(ExperimentConfig):
    """
    Configuration for Experiment 3, Sub-experiment 7.
    """
    experiment_name: str = "Experiment 3 - Sub-experiment 7"
    experiment: int = 3
    sub_experiment: int = 7

class Experiment_3_8_Config(ExperimentConfig):
    """
    Configuration for Experiment 3, Sub-experiment 8.
    """
    experiment_name: str = "Experiment 3 - Sub-experiment 8"
    experiment: int = 3
    sub_experiment: int = 8

class Experiment_3_ConfigLoader():
    """
    Loader for Experiment 3 configurations.
    """
    def __init__(self, sub_experiment: int):
        if sub_experiment not in [-1, 1, 2, 3, 4, 5, 6, 7, 8]:
            raise ValueError("Sub-experiment must be between 1 and 8.")

        if sub_experiment == -1:  # Load all configurations
            self.configs = [
                Experiment_3_1_Config(),
                Experiment_3_2_Config(),
                Experiment_3_3_Config(),
                Experiment_3_4_Config(),
                Experiment_3_5_Config(),
                Experiment_3_6_Config(),
                Experiment_3_7_Config(),
                Experiment_3_8_Config()
            ]
        else:  # Load specific sub-experiment configuration
            config_class = globals().get(f'Experiment_3_{sub_experiment}_Config')
            if config_class is None:
                raise ValueError(f"Configuration class for sub_experiment {sub_experiment} not found.")
            self.config = config_class()

    def get_configs(self):
        """
        Get the configurations for the specified sub-experiment or all configurations.

        :return: A list of configuration instances or a single configuration instance.
        """
        return self.configs if hasattr(self, 'configs') else self.config