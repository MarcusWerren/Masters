from ..base_dataset_configs import (
    TrainSetConfig,
    ValidSetConfig,
    TestSetConfig,
    DatasetConfig,
)

from ...image_properties_configs import ImageProperties, ShapesProperties


class Dataset_1_2_Config(DatasetConfig):
    """
    Configuration for Dataset 1.2.

    Properties of the dataset are defined here:
        - 2x2 squares
        - minimum distance between shapes is 5 pixels
        - general properties of the image are defined in ImageProperties
        - doubled number of samples 
        - Train set will only contain odd number of samples, as we will discard half of the samples
        - Validation set will only contain odd number of samples, as we will discard half of the samples
        - Test set will contain all number of samples

    This dataset is used for training, validation, and testing of models.
    """
    train_set_config: TrainSetConfig = TrainSetConfig(
        shape_pool={
            "1": [
                [1, 1],
                [1, 1]
            ]
        },
        num_samples=16000, # double as we will discard half of the samples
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
        num_samples=3200, # double as we will discard half of the samples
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
        image_properties=ImageProperties(shapes_properties=ShapesProperties(min_distance=5)),
        seed=45245625
    )