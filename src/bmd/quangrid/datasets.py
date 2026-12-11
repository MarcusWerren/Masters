import os

import torch
from torch.utils.data import Dataset

from typing import Dict, Any, List, Optional

import albumentations as A
from albumentations.pytorch import ToTensorV2


class BinaryMatrixDataset(Dataset):
    """
    Dataset class for binary images containing shapes.
    """
    def __init__(
        self,
        data: List[Dict[str, Any]],
        transform: Optional[A.Compose] = None,
    ):
        """
        Args:
            data: List of dictionaries containing image data and labels
            transform: Optional transformation to be applied to the images
        """
        self.data = data
        self.transform = transform if transform else A.Compose([ToTensorV2()])

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """
        Get a sample from the dataset.
        
        Args:
            idx: Index of the sample
            
        Returns:
            Dictionary containing:
            - 'image': Binary image tensor
            - 'num_shapes': Number of shapes in the image
        """
        sample = self.data[idx]
        image = self.transform(image=sample['image'])['image'].float()
        label = torch.tensor(sample['num_shapes']).float()
            
        return image, label
