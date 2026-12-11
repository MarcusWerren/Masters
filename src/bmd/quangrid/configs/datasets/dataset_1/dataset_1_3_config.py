from ..base_dataset_configs import (
    TrainSetConfig,
    ValidSetConfig,
    TestSetConfig,
    DatasetConfig,
)

from ...image_properties_configs import ImageProperties, ShapesProperties


class Dataset_1_3_Config(DatasetConfig):
    """
    Configuration for Dataset 1.3.

    Properties of the dataset are defined here:
    - 2x2 squares
    - minimum distance between shapes is 5 pixels
    - general properties of the image are defined in ImageProperties
    - Train set will only contain 1-8 number of shapes
    - Valid set will only contain 9-12 number of shapes
    - Test set will contain 1-12 number of shapes

    This dataset is used for training, validation, and testing of models.
    """
    train_set_config: TrainSetConfig = TrainSetConfig(
        shape_pool={
            "1": [
                [1, 1],
                [1, 1]
            ]
        },
        image_properties=ImageProperties(shapes_properties=ShapesProperties(min_distance=5)),
        seed=None
    )

    valid_set_config: ValidSetConfig = ValidSetConfig(
        shape_pool={
            "1": [
                [1, 1],
                [1, 1]
            ]
        },
        min_shapes=9,
        max_shapes=12,
        image_properties=ImageProperties(shapes_properties=ShapesProperties(min_distance=5)),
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
        max_shapes=12,
        image_properties=ImageProperties(shapes_properties=ShapesProperties(min_distance=5)),
        seed=45245625
    )