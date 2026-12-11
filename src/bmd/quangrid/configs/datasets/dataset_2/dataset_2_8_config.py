from ..base_dataset_configs import (
    TrainSetConfig,
    ValidSetConfig,
    TestSetConfig,
    DatasetConfig,
)

from ...image_properties_configs import ImageProperties, Property_Range, OcclusionProperties


class Dataset_2_8_Config(DatasetConfig):
    """
    Configuration for Dataset 2.8.

    Properties of the dataset are defined here:
        - 2x2 squares
        - general properties of the image are defined in ImageProperties
        - background occlusion is applied to the dataset

    This dataset is used for training, validation, and testing of models.
    """
    train_set_config: TrainSetConfig = TrainSetConfig(
        shape_pool={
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
            ],
            "5": [
                [1, 1, 1, 1, 1],
                [1, 1, 1, 1, 1],
                [1, 1, 1, 1, 1],
                [1, 1, 1, 1, 1],
                [1, 1, 1, 1, 1]
            ],
            "6": [
                [1, 1, 1, 1, 1, 1],
                [1, 1, 1, 1, 1, 1],
                [1, 1, 1, 1, 1, 1],
                [1, 1, 1, 1, 1, 1],
                [1, 1, 1, 1, 1, 1],
                [1, 1, 1, 1, 1, 1]
            ]
        },
        image_properties=ImageProperties(occlusions=OcclusionProperties(
            occlusion_probability=1.0,
            line_intensity=0.5, 
            min_line_length_factor=0.6,
            occlusion_size=Property_Range(min=1.0, max=3.0),
        )),
        seed=None
    )

    valid_set_config: ValidSetConfig = ValidSetConfig(
        shape_pool={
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
            ],
            "5": [
                [1, 1, 1, 1, 1],
                [1, 1, 1, 1, 1],
                [1, 1, 1, 1, 1],
                [1, 1, 1, 1, 1],
                [1, 1, 1, 1, 1]
            ],
            "6": [
                [1, 1, 1, 1, 1, 1],
                [1, 1, 1, 1, 1, 1],
                [1, 1, 1, 1, 1, 1],
                [1, 1, 1, 1, 1, 1],
                [1, 1, 1, 1, 1, 1],
                [1, 1, 1, 1, 1, 1]
            ]
        },
        image_properties=ImageProperties(occlusions=OcclusionProperties(
            occlusion_probability=1.0,
            line_intensity=0.5, 
            min_line_length_factor=0.6,
            occlusion_size=Property_Range(min=1.0, max=3.0),
        )),
        seed=None
    )

    test_set_config: TestSetConfig = TestSetConfig(
        shape_pool={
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
            ],
            "5": [
                [1, 1, 1, 1, 1],
                [1, 1, 1, 1, 1],
                [1, 1, 1, 1, 1],
                [1, 1, 1, 1, 1],
                [1, 1, 1, 1, 1]
            ],
            "6": [
                [1, 1, 1, 1, 1, 1],
                [1, 1, 1, 1, 1, 1],
                [1, 1, 1, 1, 1, 1],
                [1, 1, 1, 1, 1, 1],
                [1, 1, 1, 1, 1, 1],
                [1, 1, 1, 1, 1, 1]
            ]
        },
        image_properties=ImageProperties(occlusions=OcclusionProperties(
            occlusion_probability=1.0,
            line_intensity=0.5, 
            min_line_length_factor=0.6,
            occlusion_size=Property_Range(min=1.0, max=3.0),
        )),
        seed=53467347
    )