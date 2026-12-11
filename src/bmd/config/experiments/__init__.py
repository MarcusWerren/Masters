from .experiment_1_config import Experiment_1_ConfigLoader
from .experiment_2_config import Experiment_2_ConfigLoader
from .experiment_3_config import Experiment_3_ConfigLoader
from .experiment_4_config import Experiment_4_ConfigLoader
from .experiment_5_config import Experiment_5_ConfigLoader


def load_experiment_config(experiment_number: int, sub_experiment: int):
    """
    Load the configuration for a specific experiment and sub-experiment.

    :param experiment_number: The number of the experiment (1, 2, 3, or 4).
    :param sub_experiment: The sub-experiment number (-1 for all, or 1-5).
    :return: An instance of the corresponding configuration loader.
    """
    if experiment_number == 1:
        return Experiment_1_ConfigLoader(sub_experiment)
    elif experiment_number == 2:
        return Experiment_2_ConfigLoader(sub_experiment)
    elif experiment_number == 3:
        return Experiment_3_ConfigLoader(sub_experiment)
    elif experiment_number == 4:
        return Experiment_4_ConfigLoader(sub_experiment)
    elif experiment_number == 5:
        return Experiment_5_ConfigLoader(sub_experiment)
    else:
        raise ValueError("Invalid experiment number. Must be between 1 and 5.")


__all__ = [
    "load_experiment_config"
]