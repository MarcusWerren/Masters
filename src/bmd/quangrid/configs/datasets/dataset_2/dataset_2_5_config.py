from ..base_dataset_configs import (
    TrainSetConfig,
    ValidSetConfig,
    TestSetConfig,
    DatasetConfig,
)

from ...image_properties_configs import ImageProperties, Property_Range

class Dataset_2_5_Config(DatasetConfig):
    """
    Configuration for Dataset 2.5.

    Properties of the dataset are defined here:
        - 2x2 squares
        - general properties of the image are defined in ImageProperties
        - Noise invariance is applied to the dataset

    This dataset is used for training, validation, and testing of models.
    """
    train_set_config: TrainSetConfig = TrainSetConfig(
        shape_pool={
            "1": [
                [1]
            ],
            "2": [
                [1, 1],
                [1, 1]
            ],
            "3": [
                [1, 1, 1],
                [1, 1, 1],
                [1, 1, 1]
            ],
            "4": [
                [1, 1, 1, 1],
                [1, 1, 1, 1],
                [1, 1, 1, 1],
                [1, 1, 1, 1]
            ]
        },
        image_properties=ImageProperties(transform='noisy'),
        seed=None
    )

    valid_set_config: ValidSetConfig = ValidSetConfig(
        shape_pool={
            "1": [
                [1]
            ],
            "2": [
                [1, 1],
                [1, 1]
            ],
            "3": [
                [1, 1, 1],
                [1, 1, 1],
                [1, 1, 1]
            ],
            "4": [
                [1, 1, 1, 1],
                [1, 1, 1, 1],
                [1, 1, 1, 1],
                [1, 1, 1, 1]
            ]
        },
        image_properties=ImageProperties(transform='noisy'),
        seed=None
    )

    test_set_config: TestSetConfig = TestSetConfig(
        shape_pool={
            "1": [
                [1]
            ],
            "2": [
                [1, 1],
                [1, 1]
            ],
            "3": [
                [1, 1, 1],
                [1, 1, 1],
                [1, 1, 1]
            ],
            "4": [
                [1, 1, 1, 1],
                [1, 1, 1, 1],
                [1, 1, 1, 1],
                [1, 1, 1, 1]
            ]
        },
        image_properties=ImageProperties(transform='noisy'),
        seed=53467347
    )