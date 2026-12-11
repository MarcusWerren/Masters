# Misc imports
from abc import ABC
from torch.utils.data import DataLoader
from random import Random

# local imports
from .datasets import BinaryMatrixDataset
from .generators import DataGenerator
from .transforms import (
    general_train_transform, general_test_transform,
    standard_train_transform, standard_test_transform,
    noisy_train_transform, noisy_test_transform
)
from ..visualization.visualization import visualize_binary_heatmap

# Dataset configuration imports
from .configs.datasets.dataset_1 import (
    Dataset_1_1_Config,
    Dataset_1_2_Config,
    Dataset_1_3_Config,
    Dataset_1_4_Config,
    Dataset_1_5_Config
)

from .configs.datasets.dataset_2 import (
    Dataset_2_0_Config,
    Dataset_2_1_Config,
    Dataset_2_2_Config,
    Dataset_2_3_Config,
    Dataset_2_4_Config,
    Dataset_2_5_Config,
    Dataset_2_6_Config,
    Dataset_2_7_Config,
    Dataset_2_8_Config
)

from .configs.datasets.dataset_3 import (
    Dataset_3_1_Config,
    Dataset_3_2_Config,
    Dataset_3_3_Config,
    Dataset_3_4_Config,
    Dataset_3_5_Config,
    Dataset_3_6_Config,
    Dataset_3_7_Config,
    Dataset_3_8_Config
)

from .configs.datasets.dataset_4 import (
    Dataset_4_3_Config,
    Dataset_4_4_Config
)

class DatasetConfigLoader:
    def __init__(self):
        pass

    def load_config(self, experiment: int, sub_experiment: int):
        """
        Load the dataset configuration based on the experiment and sub_experiment.
        """
        if experiment == 1:
            if sub_experiment == 1:
                return Dataset_1_1_Config()
            elif sub_experiment == 2:
                return Dataset_1_2_Config()
            elif sub_experiment == 3:
                return Dataset_1_3_Config()
            elif sub_experiment == 4:
                return Dataset_1_4_Config()
            elif sub_experiment == 5:
                return Dataset_1_5_Config()
            else:
                raise ValueError(f"Invalid sub_experiment: {sub_experiment}. Must be 1, 2, 3, 4, or 5.")
        elif experiment == 2:
            if sub_experiment == 0:
                return Dataset_2_0_Config()
            elif sub_experiment == 1:
                return Dataset_2_1_Config()
            elif sub_experiment == 2:
                return Dataset_2_2_Config()
            elif sub_experiment == 3:
                return Dataset_2_3_Config()
            elif sub_experiment == 4:
                return Dataset_2_4_Config()
            elif sub_experiment == 5:
                return Dataset_2_5_Config()
            elif sub_experiment == 6:
                return Dataset_2_6_Config()
            elif sub_experiment == 7:
                return Dataset_2_7_Config()
            elif sub_experiment == 8:
                return Dataset_2_8_Config()
            else:
                raise ValueError(f"Invalid sub_experiment: {sub_experiment}. Must be 0, 1, 2, 3, 4, 5, 6, 7, or 8.")
        elif experiment == 3:
            if sub_experiment == 1:
                return Dataset_3_1_Config()
            elif sub_experiment == 2:
                return Dataset_3_2_Config()
            elif sub_experiment == 3:
                return Dataset_3_3_Config()
            elif sub_experiment == 4:
                return Dataset_3_4_Config()
            elif sub_experiment == 5:
                return Dataset_3_5_Config()
            elif sub_experiment == 6:
                return Dataset_3_6_Config()
            elif sub_experiment == 7:
                return Dataset_3_7_Config()
            elif sub_experiment == 8:
                return Dataset_3_8_Config()
            else:
                raise ValueError(f"Invalid sub_experiment: {sub_experiment}. Must be 1, 2, 3, 4, 5, 6, 7, or 8.")
            
        elif experiment == 4:
            if sub_experiment == 3:
                return Dataset_4_3_Config()
            elif sub_experiment == 4:
                return Dataset_4_4_Config()
            else:
                raise ValueError(f"Invalid sub_experiment: {sub_experiment}. Must be 3 or 4.")
            pass
        else:
            raise ValueError(f"Invalid experiment: {experiment}. Must be 1, 2, 3, or 4.")

class Dataset_Loader(ABC):
    """
    Base class for dataset loaders.
    """

    def __init__(self, sub_experiment: int, verbose: bool = False):
        self.sub_experiment = sub_experiment
        self.config = None
        self.train_set = None
        self.valid_set = None
        self.test_set = None
        self.verbose = verbose

    def _get_train_transform(self):
        # Get the transform based on the configuration
        if self.config.train_set_config.image_properties.transform == 'standard':
            return standard_train_transform
        elif self.config.train_set_config.image_properties.transform == 'noisy':
            return noisy_train_transform
        elif self.config.train_set_config.image_properties.transform == 'general':
            return general_train_transform
        else:
            return None
        
    def _get_valid_transform(self):
        # Get the transform based on the configuration
        if self.config.valid_set_config.image_properties.transform == 'standard':
            return standard_test_transform
        elif self.config.valid_set_config.image_properties.transform == 'noisy':
            return noisy_test_transform
        elif self.config.valid_set_config.image_properties.transform == 'general':
            return general_test_transform
        else:
            return None
        
    def _get_test_transform(self):
        # Get the transform based on the configuration
        if self.config.test_set_config.image_properties.transform == 'standard':
            return standard_test_transform
        elif self.config.test_set_config.image_properties.transform == 'noisy':
            return noisy_test_transform
        elif self.config.test_set_config.image_properties.transform == 'general':
            return general_test_transform
        else:
            return None

    def _generate_train_set(self):
        # Get train set
        train_set = BinaryMatrixDataset(
            data=DataGenerator(**self.config.train_set_config.model_dump()).generate_data(verbose=self.verbose),
            transform=self._get_train_transform()
        )

        return train_set

    def _generate_valid_set(self):
        # Get valid set
        valid_set = BinaryMatrixDataset(
            data=DataGenerator(**self.config.valid_set_config.model_dump()).generate_data(verbose=self.verbose),
            transform=self._get_valid_transform()
        )

        return valid_set

    def _generate_test_set(self):
        # Get test set        
        test_set = BinaryMatrixDataset(
            data=DataGenerator(**self.config.test_set_config.model_dump()).generate_data(verbose=self.verbose),
            transform=self._get_test_transform()
        )

        return test_set

    def _create_dataloaders(self, train_set, valid_set, test_set, batch_size: int = 256):
        # Create train loader
        train_loader = DataLoader(
            train_set,
            batch_size=batch_size,
            shuffle=True,
            drop_last=True,
            pin_memory=False
        )

        # Create test loader
        valid_loader = DataLoader(
            valid_set,
            batch_size=batch_size,
            shuffle=True,
            drop_last=True,
            pin_memory=False
        )

        # Create test loader
        test_loader = DataLoader(
            test_set,
            batch_size=batch_size,
            shuffle=True,
            drop_last=True,
            pin_memory=False
        )

        return train_loader, valid_loader, test_loader
    
    def get_config(self):
        """
        Get the configuration for the dataset loader.
        """
        return self.config
    
    def get_datasets(self):
        """
        Get the datasets for training, validation, and testing.
        """
        return self.train_set, self.valid_set, self.test_set

    def get_dataloaders(self, batch_size: int = 256):
        """
        Get the dataloaders for training, validation, and testing.
        """
        train_set, valid_set, test_set = self.get_datasets()

        if not all([train_set, valid_set, test_set]):
            raise ValueError("Datasets are not properly initialized. Please ensure that train, valid, and test sets are generated.")

        return self._create_dataloaders(train_set, valid_set, test_set, batch_size=batch_size)

    def visualize(self, dataset, num_samples=3, random_sampling: bool = True):
        """
        Visualize a few samples from the dataset.
        """
        import matplotlib.pyplot as plt

        samples = []
        titles = []
        for i in range(num_samples):
            if random_sampling:
                i = Random().randint(0, len(dataset) - 1) # fetch the sample index for the title
            sample = dataset[i]
            samples.append(sample[0][0])
            titles.append(f"Sample {i + 1}")

        visualize_binary_heatmap(
            samples,  
            cmap='viridis',
            titles=titles,
            ncols=3,
            fig_size=(12, 4)
        )


class Dataset_1_Loader(Dataset_Loader):
    """
    Dataset loader for Dataset 1.
    """
    def __init__(self, sub_experiment, verbose=False):
        super().__init__(sub_experiment, verbose=verbose)

        if self.sub_experiment == 1:
            self.config = Dataset_1_1_Config()
        elif self.sub_experiment == 2:
            self.config = Dataset_1_2_Config()
        elif self.sub_experiment == 3:
            self.config = Dataset_1_3_Config()
        elif self.sub_experiment == 4:
            self.config = Dataset_1_4_Config()
        elif self.sub_experiment == 5:
            self.config = Dataset_1_5_Config()
        else:
            raise ValueError(f"Invalid sub_experiment: {self.sub_experiment}. Must be 1, 2, 3, 4, or 5.")

        self.train_set = self._generate_train_set()
        self.valid_set = self._generate_valid_set()
        self.test_set = self._generate_test_set()


    def _generate_train_set(self):
        """Override the method to generate the train set."""
        # Get train set
        temp_train_data = DataGenerator(**self.config.train_set_config.model_dump()).generate_data()
        if self.sub_experiment == 2:
            # Note: This is a temporary fix to ensure that the training set has odd shapes only.
            #       This is to ensure that the training set and validation set have different shapes.
            train_data = {}
            new_index = 0
            for i in temp_train_data:
                if temp_train_data[i].get('num_shapes') % 2 != 0: # adding odd shapes only
                    train_data[new_index] = temp_train_data[i]
                    new_index += 1
                else:
                    continue
        else:
            train_data = temp_train_data

        train_set = BinaryMatrixDataset(
            data=train_data,
            transform=self._get_train_transform()
        )

        return train_set

    def _generate_valid_set(self):
        """Override the method to generate the valid set."""
        # Get valid set
        temp_valid_data = DataGenerator(**self.config.valid_set_config.model_dump()).generate_data()
        if self.sub_experiment == 2:
            # Note: This is a temporary fix to ensure that the validation set has even shapes only.
            #      This is to ensure that the validation set and training set have different shapes.
            valid_data = {}
            new_index = 0
            for i in temp_valid_data:
                if temp_valid_data[i].get('num_shapes') % 2 == 0: # adding even shapes only
                    valid_data[new_index] = temp_valid_data[i]
                    new_index += 1
                else:
                    continue
        else:
            valid_data = temp_valid_data

        valid_set = BinaryMatrixDataset(
            data=valid_data,
            transform=self._get_valid_transform()
        )

        return valid_set

    
class Dataset_2_Loader(Dataset_Loader):
    """
    Dataset loader for Dataset 2.
    """
    def __init__(self, sub_experiment, verbose=False):
        super().__init__(sub_experiment, verbose=verbose)

        if self.sub_experiment == 0:
            self.config = Dataset_2_0_Config()
        elif self.sub_experiment == 1:
            self.config = Dataset_2_1_Config()
        elif self.sub_experiment == 2:
            self.config = Dataset_2_2_Config()
        elif self.sub_experiment == 3:
            self.config = Dataset_2_3_Config()
        elif self.sub_experiment == 4:
            self.config = Dataset_2_4_Config()
        elif self.sub_experiment == 5:
            self.config = Dataset_2_5_Config()
        elif self.sub_experiment == 6:
            self.config = Dataset_2_6_Config()
        elif self.sub_experiment == 7:
            self.config = Dataset_2_7_Config()
        elif self.sub_experiment == 8:
            self.config = Dataset_2_8_Config()
        else:
            raise ValueError(f"Invalid sub_experiment: {self.sub_experiment}. Must be 0, 1, 2, 3, 4, 5, 6, 7, or 8.")
        
        self.train_set = self._generate_train_set()
        self.valid_set = self._generate_valid_set()
        self.test_set = self._generate_test_set()

class Dataset_3_Loader(Dataset_Loader):
    """
    Dataset loader for Dataset 3.
    """
    def __init__(self, sub_experiment, verbose=False):
        super().__init__(sub_experiment, verbose=verbose)

        if self.sub_experiment == 1:
            self.config = Dataset_3_1_Config()
        elif self.sub_experiment == 2:
            self.config = Dataset_3_2_Config()
        elif self.sub_experiment == 3:
            self.config = Dataset_3_3_Config()
        elif self.sub_experiment == 4:
            self.config = Dataset_3_4_Config()
        elif self.sub_experiment == 5:
            self.config = Dataset_3_5_Config()
        elif self.sub_experiment == 6:
            self.config = Dataset_3_6_Config()
        elif self.sub_experiment == 7:
            self.config = Dataset_3_7_Config()
        elif self.sub_experiment == 8:
            self.config = Dataset_3_8_Config()
        else:
            raise ValueError(f"Invalid sub_experiment: {self.sub_experiment}. Must be 1, 2, 3, 4, 5, 6, 7, or 8.")
        
        self.train_set = self._generate_train_set()
        self.valid_set = self._generate_valid_set()
        self.test_set = self._generate_test_set()


class Dataset_4_Loader(Dataset_Loader):
    """
    Dataset loader for Dataset 4.
    """
    def __init__(self, sub_experiment, verbose=False):
        super().__init__(sub_experiment, verbose=verbose)


        if self.sub_experiment == 1:

            for i in range(0, 9):  # 0-8
                config_class = globals().get(f'Dataset_2_{i}_Config')
                if config_class is None:
                    raise ValueError(f"Configuration class for sub_experiment {i} not found.")
                self.config = config_class()
                self.config.train_set_config.num_samples = 1000
                self.config.valid_set_config.num_samples = 128
                self.config.test_set_config.num_samples = 600

                if i == 0:
                    self.train_set = self._generate_train_set()
                    self.valid_set = self._generate_valid_set()
                    self.test_set = self._generate_test_set()
                else:
                    self.train_set += self._generate_train_set()
                    self.valid_set += self._generate_valid_set()
                    self.test_set += self._generate_test_set()

        elif self.sub_experiment == 2:

            for i in range(1, 9):  # 1-8
                config_class = globals().get(f'Dataset_3_{i}_Config')
                if config_class is None:
                    raise ValueError(f"Configuration class for sub_experiment {i} not found.")
                self.config = config_class()
                self.config.train_set_config.num_samples = 1000
                self.config.valid_set_config.num_samples = 128
                self.config.test_set_config.num_samples = 600

                if i == 1:
                    self.train_set = self._generate_train_set()
                    self.valid_set = self._generate_valid_set()
                    self.test_set = self._generate_test_set()
                else:
                    self.train_set += self._generate_train_set()
                    self.valid_set += self._generate_valid_set()
                    self.test_set += self._generate_test_set()


        elif self.sub_experiment in [3, 4]:
            if self.sub_experiment == 3:
                self.config = Dataset_4_3_Config()
            elif self.sub_experiment == 4:
                self.config = Dataset_4_4_Config()
            else:
                raise ValueError(f"Invalid sub_experiment: {self.sub_experiment}. Must be 1, 2, 3, or 4.")
            
            self.train_set = self._generate_train_set()
            self.valid_set = self._generate_valid_set()
            self.test_set = self._generate_test_set()
        else:
            raise ValueError(f"Invalid sub_experiment: {self.sub_experiment}. Must be 1, 2, 3, or 4.")
