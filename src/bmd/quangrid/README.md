# QuanGrid

QuanGrid generates the synthetic counting images used in every experiment. Each image is a
32 × 32 greyscale grid containing a known number of objects. The images are generated at run time
from a configuration, not read from a fixed dataset on disk, so visual factors can be varied
independently of the count.

## Files

| File | Contents |
|---|---|
| `generators.py` | `DataGenerator`, which places objects on the grid and returns the images and their counts |
| `transforms.py` | The augmentations applied when images are loaded (`standard`, `noisy`, `general`) |
| `datasets.py` | `BinaryMatrixDataset`, a PyTorch dataset of `(image, count)` pairs |
| `loaders.py` | `Dataset_1_Loader` to `Dataset_4_Loader`, which build the train, validation and test sets of an instance, and `DatasetConfigLoader`, which returns an instance's configuration |
| `configs/image_properties_configs.py` | The image properties that can be varied (see below) |
| `configs/datasets/` | One configuration per test instance, grouped by suite |

## What a configuration controls

Every instance has a separate configuration for its training, validation and test split. Each
split sets:

- **Count range:** `min_shapes` to `max_shapes` objects per image, with the same number of images
  for each count.
- **Number of images:** `num_samples` (8,000 training, 1,600 validation and 4,000 test by default).
- **Shape pool:** the binary templates objects are drawn from, for example 2 × 2 squares or a mix
  of sizes and forms.
- **Image properties:**
  - `shapes_properties`: minimum distance between objects, rotation and flip probability, and the
    range and probability of object intensity (luminance).
  - `background_properties`: the range and probability of background noise.
  - `occlusions`: distractor lines, with their probability, intensity and size.
  - `total_activation`: an optional range for the total number of active pixels in an image.
  - `transform`: which augmentation set from `transforms.py` is applied when images are loaded.
- **Seed:** the test split of every instance has a fixed seed, so every model is evaluated on the
  same test images. The training and validation splits have no seed and are drawn afresh for each
  run.

## Instances

| Config folder | Suite | Instances |
|---|---|---|
| `dataset_1` | Core numerosity (exp1) | 1.1 single-template baseline, 1.2 interpolative, 1.3 extrapolative, 1.4 high-count in-distribution, 1.5 high-count extrapolative |
| `dataset_2` | Single factors, in distribution (exp2) | 2.0 expanded-pool baseline, 2.1 geometric scale, 2.2 spatial density, 2.3 morphological variation, 2.4 size-independent, 2.5 noise tolerance, 2.6 object luminance, 2.7 background interference, 2.8 contour interference |
| `dataset_3` | Single factors, out of distribution (exp3) | 3.1 to 3.8, the out-of-distribution versions of 2.1 to 2.8 |
| `dataset_4` | Compositional factors (exp4) | 4.3 and 4.4 |

Experiment 4 also uses two pooled instances, built in `Dataset_4_Loader`: sub-experiment 1 combines
the instances of `dataset_2`, and sub-experiment 2 combines those of `dataset_3`.

The full settings of every instance are listed in Appendix A of the dissertation.

## Generating images

```python
from src.bmd.quangrid.loaders import DatasetConfigLoader, Dataset_1_Loader
from src.bmd.quangrid.generators import DataGenerator

# The images of one split: {index: {"image": array, "num_shapes": int, "stats": dict}}
config = DatasetConfigLoader().load_config(1, 1)          # instance 1.1
images = DataGenerator(**config.test_set_config.model_dump()).generate_data()

# Ready-made PyTorch data loaders for an instance's three splits
train_loader, valid_loader, test_loader = Dataset_1_Loader(sub_experiment=1).get_dataloaders(batch_size=256)
```

To add an instance, copy an existing configuration in `configs/datasets/`, change its settings, and
register it in `DatasetConfigLoader.load_config` and the matching loader in `loaders.py`.
