from pydantic import BaseModel, Field
from typing import Optional

# General properties for the synthetic image generation
class Property_Range(BaseModel):
    min: float = Field(0.0, description="Minimum value of the range")
    max: float = Field(1.0, description="Maximum value of the range")

class BackgroundProperties(BaseModel):
    """
    Class to hold properties of the background noise.
    """
    noise: Property_Range = Field(
        default_factory=lambda: Property_Range(min=0.0, max=1.0),
        description="Range of background noise intensity"
    )
    noise_probability: float = Field(0.0, description="Probability of background noise being applied")

class ShapesProperties(BaseModel):
    """
    Class to hold properties of the shapes.
    """
    min_distance: int = Field(3, description="Minimum distance between shapes")

    rotation_probability: float = Field(0.5, description="Probability of rotating a shape")
    flip_probability: float = Field(0.5, description="Probability of flipping a shape horizontally")

    # intensity: Property_Range = Property_Range(min=1.0, max=1.0)
    intensity: Property_Range = Field(
        default_factory=lambda: Property_Range(min=1.0, max=1.0),
        description="Range of shape intensity"
    )
    intensity_probability: float = Field(1.0, description="Probability of applying shape intensity")

class OcclusionProperties(BaseModel):
    """
    Class to hold properties of the occlusions.
    """
    occlusion_probability: float = Field(1.0, description="Probability of occlusion being applied")
    line_intensity: float = Field(0.5, description="Intensity of the occlusion")
    min_line_length_factor: float = Field(0.5, description="Half the image size")
    occlusion_size: Property_Range = Field(
        default_factory=lambda: Property_Range(min=1, max=1),
        description="Size of the occlusion"
    )

class ImageProperties(BaseModel):
    """
    Class to hold properties of the generated image.
    """
    # background_properties: BackgroundProperties = BackgroundProperties()  # Background noise properties
    background_properties: BackgroundProperties = Field(
        default_factory=BackgroundProperties,
        description="Properties of the background noise"
    )
    shapes_properties: ShapesProperties = Field(
        default_factory=ShapesProperties,
        description="Properties of the shapes"
    )
    total_activation: Optional[Property_Range] = Field(
        default=None,
        description="Total activation range for the image"
    )
    occlusions: Optional[OcclusionProperties] = Field(
        default=None,
        description="Occlusion range for the image"
    )
    transform: Optional[str] = Field(
        default='standard',
        description="Transform to be applied to the image, e.g. 'noisy', 'standard', etc."
    )