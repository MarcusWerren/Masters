from ..base_dataset_configs import (
    TrainSetConfig,
    ValidSetConfig,
    TestSetConfig,
    DatasetConfig,
)

from ...image_properties_configs import ImageProperties, Property_Range

class Dataset_3_5_Config(DatasetConfig):
    """
    Configuration for Dataset 3.5.

    Properties of the dataset are defined here:
        - 2x2 squares
        - general properties of the image are defined in ImageProperties
        - Noise invariance is applied to the dataset

    Out-of-distribution design. Training and validation use the standard
    transform, so the models never see Gaussian noise during fitting, and only
    the test set carries the 'noisy' transform. This follows the same
    restrict-train / extend-test pattern used by Dataset 3.2, where the minimum
    inter-shape distance is 1 in training and 0 at test.

    Previously all three splits carried transform='noisy', which made this
    dataset identical to Dataset 2.5 and removed the distributional shift the
    instance is meant to test.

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
        image_properties=ImageProperties(transform='standard'),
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
        image_properties=ImageProperties(transform='standard'),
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