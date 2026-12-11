from ..base_dataset_configs import (
    TrainSetConfig,
    ValidSetConfig,
    TestSetConfig,
    DatasetConfig,
)

from ...image_properties_configs import ImageProperties, OcclusionProperties, ShapesProperties, Property_Range, BackgroundProperties


class Dataset_4_4_Config(DatasetConfig):
    """
    Configuration for Dataset 4.4.
    
    Properties of the dataset are defined here:
        - General dataset containing all the different invariant features from dataset 3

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
            ],
            "5": [
                [1, 1, 1, 1, 1],
                [1, 1, 1, 1, 1],
                [1, 1, 1, 1, 1],
                [1, 1, 1, 1, 1],
                [1, 1, 1, 1, 1]
            ],
            "__": [
                [1, 1, 1, 1, 1, 1]
            ],
            "z": [
                [1, 1, 0],
                [0, 1, 0],
                [0, 1, 1]
            ],
            "o": [
                [0, 1, 1, 0],
                [1, 1, 1, 1],
                [1, 1, 1, 1],
                [0, 1, 1, 0]
            ],
            "H": [
                [1, 0, 1],
                [1, 1, 1],
                [1, 0, 1]
            ]
        },
        image_properties=ImageProperties(
            total_activation=Property_Range(min=0, max=250),
            shapes_properties=ShapesProperties(
                min_distance=1,
                intensity_probability=0.5,
                intensity=Property_Range(min=0.75, max=1.0)
            ),
            background_properties=BackgroundProperties(
                noise_probability=0.5,
                noise=Property_Range(min=0.0, max=0.2)
            ),
            occlusions=OcclusionProperties(
                occlusion_probability=0.2,
                line_intensity=0.3, 
                min_line_length_factor=0.6,
                occlusion_size=Property_Range(min=1.0, max=1.0),
            )
        ),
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
            ],
            "5": [
                [1, 1, 1, 1, 1],
                [1, 1, 1, 1, 1],
                [1, 1, 1, 1, 1],
                [1, 1, 1, 1, 1],
                [1, 1, 1, 1, 1]
            ],
            "__": [
                [1, 1, 1, 1, 1, 1, 1, 1]
            ],
            "z": [
                [1, 1, 1, 0, 0],
                [0, 0, 1, 0, 0],
                [0, 0, 1, 0, 0],
                [0, 0, 1, 0, 0],
                [0, 0, 1, 1, 1]
            ],
            "/": [
                [1, 1, 0, 0, 0],
                [0, 1, 0, 0, 0],
                [0, 1, 1, 1, 0],
                [0, 0, 0, 1, 0],
                [0, 0, 0, 1, 1]
            ],
            "L": [
                [1, 0, 0, 0],
                [1, 0, 0, 0],
                [1, 0, 0, 0],
                [1, 1, 1, 1]
            ],
            "+": [
                [0, 0, 1, 0, 0],
                [0, 0, 1, 0, 0],
                [1, 1, 1, 1, 1],
                [0, 0, 1, 0, 0],
                [0, 0, 1, 0, 0]
            ],
            "O": [
                [1, 1, 1, 1],
                [1, 0, 0, 1],
                [1, 0, 0, 1],
                [1, 1, 1, 1]
            ],
            "U": [
                [1, 0, 0, 1],
                [1, 0, 0, 1],
                [1, 0, 0, 1],
                [1, 1, 1, 1]
            ],
            "H": [
                [1, 0, 0, 1],
                [1, 0, 0, 1],
                [1, 1, 1, 1],
                [1, 0, 0, 1],
                [1, 0, 0, 1]
            ],
            "o": [
                [0, 1, 1, 1, 0],
                [1, 1, 0, 1, 1],
                [1, 0, 0, 0, 1],
                [1, 1, 0, 1, 1],
                [0, 1, 1, 1, 0]
            ],
            "triangle": [
                [1, 0, 0, 0, 0],
                [1, 1, 0, 0, 0],
                [1, 1, 1, 0, 0],
                [1, 1, 1, 1, 0],
                [1, 1, 1, 1, 1]
            ],
            "diamond": [
                [0, 0, 1, 0, 0],
                [0, 1, 1, 1, 0],
                [1, 1, 1, 1, 1],
                [0, 1, 1, 1, 0],
                [0, 0, 1, 0, 0]
            ]
        },
        image_properties=ImageProperties(
            total_activation=Property_Range(min=16, max=150),
            shapes_properties=ShapesProperties(
                min_distance=1,
                intensity_probability=0.5,
                intensity=Property_Range(min=0.5, max=1.0)
            ),
            background_properties=BackgroundProperties(
                noise_probability=0.5,
                noise=Property_Range(min=0.0, max=0.35)
            ),
            occlusions=OcclusionProperties(
                occlusion_probability=0.2,
                line_intensity=0.3, 
                min_line_length_factor=0.6,
                occlusion_size=Property_Range(min=1.0, max=6.0),
            )
        ),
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
            ],
            "5": [
                [1, 1, 1, 1, 1],
                [1, 1, 1, 1, 1],
                [1, 1, 1, 1, 1],
                [1, 1, 1, 1, 1],
                [1, 1, 1, 1, 1]
            ],
            "__": [
                [1, 1, 1, 1, 1, 1, 1, 1]
            ],
            "z": [
                [1, 1, 1, 0, 0],
                [0, 0, 1, 0, 0],
                [0, 0, 1, 0, 0],
                [0, 0, 1, 0, 0],
                [0, 0, 1, 1, 1]
            ],
            "/": [
                [1, 1, 0, 0, 0],
                [0, 1, 0, 0, 0],
                [0, 1, 1, 1, 0],
                [0, 0, 0, 1, 0],
                [0, 0, 0, 1, 1]
            ],
            "L": [
                [1, 0, 0, 0],
                [1, 0, 0, 0],
                [1, 0, 0, 0],
                [1, 1, 1, 1]
            ],
            "+": [
                [0, 0, 1, 0, 0],
                [0, 0, 1, 0, 0],
                [1, 1, 1, 1, 1],
                [0, 0, 1, 0, 0],
                [0, 0, 1, 0, 0]
            ],
            "O": [
                [1, 1, 1, 1],
                [1, 0, 0, 1],
                [1, 0, 0, 1],
                [1, 1, 1, 1]
            ],
            "U": [
                [1, 0, 0, 1],
                [1, 0, 0, 1],
                [1, 0, 0, 1],
                [1, 1, 1, 1]
            ],
            "H": [
                [1, 0, 0, 1],
                [1, 0, 0, 1],
                [1, 1, 1, 1],
                [1, 0, 0, 1],
                [1, 0, 0, 1]
            ],
            "o": [
                [0, 1, 1, 1, 0],
                [1, 1, 0, 1, 1],
                [1, 0, 0, 0, 1],
                [1, 1, 0, 1, 1],
                [0, 1, 1, 1, 0]
            ],
            "triangle": [
                [1, 0, 0, 0, 0],
                [1, 1, 0, 0, 0],
                [1, 1, 1, 0, 0],
                [1, 1, 1, 1, 0],
                [1, 1, 1, 1, 1]
            ],
            "diamond": [
                [0, 0, 1, 0, 0],
                [0, 1, 1, 1, 0],
                [1, 1, 1, 1, 1],
                [0, 1, 1, 1, 0],
                [0, 0, 1, 0, 0]
            ]
        },
        image_properties=ImageProperties(
            total_activation=Property_Range(min=16, max=150),
            shapes_properties=ShapesProperties(
                min_distance=1,
                intensity_probability=0.5,
                intensity=Property_Range(min=0.5, max=1.0)
            ),
            background_properties=BackgroundProperties(
                noise_probability=0.5,
                noise=Property_Range(min=0.0, max=0.35)
            ),
            occlusions=OcclusionProperties(
                occlusion_probability=0.2,
                line_intensity=0.3, 
                min_line_length_factor=0.6,
                occlusion_size=Property_Range(min=1.0, max=6.0),
            )
        ),
        seed=45245625
    )