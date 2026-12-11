import albumentations as A
from albumentations.pytorch import ToTensorV2


# Transforms for training and testing datasets
standard_train_transform = A.Compose([
    A.ToFloat(max_value=1.0),  # Convert to float first
    A.RandomRotate90(p=0.5),
    A.HorizontalFlip(p=0.5),
    A.VerticalFlip(p=0.5),
    ToTensorV2()
])

standard_test_transform = A.Compose([
    A.ToFloat(max_value=1.0),  # Convert to float first
    ToTensorV2()
])



# Noisy train and test transforms, can be used for a binary dataset
# These transforms add Gaussian noise to the images, which can help in training models that are robust
noisy_train_transform = A.Compose([
    A.ToFloat(max_value=1.0),  # Convert to float first
    A.RandomRotate90(p=0.5),
    A.HorizontalFlip(p=0.5),
    A.VerticalFlip(p=0.5),
    # A.GaussNoise(std_range=(0.01, 0.2), mean_range=(0, 0), noise_scale_factor=0.4, p=1.0), # v2.0.9
    A.GaussNoise(var_limit=(0.01, 0.05), mean=0.1, p=1.0), # v1.3.1
    ToTensorV2()
])

noisy_test_transform = A.Compose([
    A.ToFloat(max_value=1.0),  # Convert to float first
    # A.GaussNoise(std_range=(0.01, 0.2), mean_range=(0, 0), noise_scale_factor=0.4, p=1.0), # v2.0.9
    A.GaussNoise(var_limit=(0.01, 0.05), mean=0.1, p=1.0), # v1.3.1
    ToTensorV2()
])




# General train transform, can be used for a binary dataset
general_train_transform = A.Compose([
    A.ToFloat(max_value=1.0),  # Convert to float first
    A.RandomRotate90(p=0.5),
    A.HorizontalFlip(p=0.5),
    A.VerticalFlip(p=0.5),
    ToTensorV2()
])

# General test transform, can be used for a binary dataset
general_test_transform = A.Compose([
    A.ToFloat(max_value=1.0),  # Convert to float first
    ToTensorV2()
])
