from ..base_dataset_configs import (
    TrainSetConfig,
    ValidSetConfig,
    TestSetConfig,
    DatasetConfig,
)

from ...image_properties_configs import ImageProperties, ShapesProperties, Property_Range


class Dataset_3_6_Config(DatasetConfig):
    """
    Configuration for Dataset 3.6.

    Properties of the dataset are defined here:
        - 2x2 squares
        - general properties of the image are defined in ImageProperties
        - Pixel invariance is applied to the dataset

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
        image_properties=ImageProperties(shapes_properties=ShapesProperties(
            intensity_probability=1.0,
            intensity=Property_Range(min=0.75, max=1.0)
        )),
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
        image_properties=ImageProperties(shapes_properties=ShapesProperties(
            intensity_probability=1.0,
            intensity=Property_Range(min=0.5, max=1.0)
        )),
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
        image_properties=ImageProperties(shapes_properties=ShapesProperties(
            intensity_probability=1.0,
            intensity=Property_Range(min=0.5, max=1.0)
        )),
        seed=53467347
    )