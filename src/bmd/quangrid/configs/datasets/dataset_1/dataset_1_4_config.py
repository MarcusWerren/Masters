from ..base_dataset_configs import (
    TrainSetConfig,
    ValidSetConfig,
    TestSetConfig,
    DatasetConfig,
)

from ...image_properties_configs import ImageProperties, ShapesProperties


class Dataset_1_4_Config(DatasetConfig):
    """
    Configuration for Dataset 1.4.

    Properties of the dataset are defined here:
        - 2x2 squares
        - minimum distance between shapes is 5 pixels
        - general properties of the image are defined in ImageProperties
        - All datasets will contain a variable number of shapes ranging from 1 to 80

    This dataset is used for training, validation, and testing of models.
    """
    train_set_config: TrainSetConfig = TrainSetConfig(
        shape_pool={
            "1": [
                [1, 1],
                [1, 1]
            ]
        },
        num_samples=16000,
        min_shapes=1,
        max_shapes=80,
        image_properties=ImageProperties(shapes_properties=ShapesProperties(min_distance=1)),
        seed=None
    )

    valid_set_config: ValidSetConfig = ValidSetConfig(
        shape_pool={
            "1": [
                [1, 1],
                [1, 1]
            ]
        },
        num_samples=3200,
        min_shapes=1,
        max_shapes=80,
        image_properties=ImageProperties(shapes_properties=ShapesProperties(min_distance=1)),
        seed=None
    )

    test_set_config: TestSetConfig = TestSetConfig(
        shape_pool={
            "1": [
                [1, 1],
                [1, 1]
            ]
        },
        min_shapes=1,
        max_shapes=80,
        image_properties=ImageProperties(shapes_properties=ShapesProperties(min_distance=1)),
        seed=45245625
    )