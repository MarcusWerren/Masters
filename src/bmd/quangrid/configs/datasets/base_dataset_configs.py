from pydantic import BaseModel, Field

from typing import Optional

from ..image_properties_configs import ImageProperties

class TrainSetConfig(BaseModel):
    shape_pool: dict = Field(..., description="Dictionary of shape pools for the training set")
    matrix_size: int = Field(32, description="Size of the matrix for the training set")
    num_samples: int = Field(8000, description="Number of samples in the training set")
    min_shapes: int = Field(1, description="Minimum number of shapes in each sample")
    max_shapes: int = Field(8, description="Maximum number of shapes in each sample")
    image_properties: ImageProperties = Field(
        default_factory=ImageProperties,
        description="Default image properties for the training set"
    )
    cache_size: int = Field(8000, description="Size of the cache for the training set")
    seed: Optional[int] = None


class ValidSetConfig(BaseModel):
    shape_pool: dict = Field(..., description="Dictionary of shape pools for the validation set")
    matrix_size: int = Field(32, description="Size of the matrix for the validation set")
    num_samples: int = Field(1600, description="Number of samples in the validation set")
    min_shapes: int = Field(1, description="Minimum number of shapes in each sample")
    max_shapes: int = Field(8, description="Maximum number of shapes in each sample")
    image_properties: ImageProperties = Field(
        default_factory=ImageProperties,
        description="Default image properties for the validation set"
    )
    cache_size: int = Field(1600, description="Size of the cache for the validation set")
    seed: Optional[int] = None


class TestSetConfig(BaseModel):
    shape_pool: dict = Field(..., description="Dictionary of shape pools for the test set")
    matrix_size: int = Field(32, description="Size of the matrix for the test set")
    num_samples: int = Field(4000, description="Number of samples in the test set")
    min_shapes: int = Field(1, description="Minimum number of shapes in each sample")
    max_shapes: int = Field(8, description="Maximum number of shapes in each sample")
    image_properties: ImageProperties = Field(
        default_factory=ImageProperties,
        description="Default image properties for the test set"
    )
    cache_size: int = Field(4000, description="Size of the cache for the test set")
    seed: Optional[int] = None


class DatasetConfig(BaseModel):
    train_set_config: TrainSetConfig = Field(
        default_factory=lambda: TrainSetConfig(
            shape_pool={}
        ),
        description="Configuration for the training set"
    )
    
    valid_set_config: ValidSetConfig = Field(
        default_factory=lambda: ValidSetConfig(
            shape_pool={}
        ),
        description="Configuration for the validation set"
    )

    test_set_config: TestSetConfig = Field(
        default_factory=lambda: TestSetConfig(
            shape_pool={}
        ),
        description="Configuration for the test set"
    )