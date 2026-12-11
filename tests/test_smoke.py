"""Smoke tests: every QuanGrid instance generates valid images, generation is reproducible
from a seed, and every model runs a forward and backward pass.

Run from the repository root with:  uv run pytest
"""
import numpy as np
import pytest
import torch

from src.bmd.quangrid.datasets import BinaryMatrixDataset
from src.bmd.quangrid.generators import DataGenerator
from src.bmd.quangrid.loaders import DatasetConfigLoader
from src.bmd.quangrid.transforms import standard_test_transform
from src.bmd.models.loaders import ModelLoader

INSTANCES = ([(1, s) for s in range(1, 6)] + [(2, s) for s in range(0, 9)]
             + [(3, s) for s in range(1, 9)] + [(4, 3), (4, 4)])
SPLITS = ("train_set_config", "valid_set_config", "test_set_config")
MODELS = ["FFNN", "CW_CNN", "SW_CNN", "CNN_LSTM", "CNN_tsaLSTM", "MiniViT"]


def small_sample(split_config, per_count=2, seed=None):
    kwargs = split_config.model_dump()
    if seed is not None:
        kwargs["seed"] = seed
    generator = DataGenerator(**kwargs)
    n = (generator.max_shapes - generator.min_shapes + 1) * per_count
    return generator, generator.generate_data(num_samples=n)


@pytest.mark.parametrize("experiment,sub_experiment", INSTANCES)
def test_instance_generates_valid_images(experiment, sub_experiment):
    config = DatasetConfigLoader().load_config(experiment, sub_experiment)
    for split in SPLITS:
        generator, data = small_sample(getattr(config, split))
        assert len(data) > 0
        for sample in data.values():
            image = np.asarray(sample["image"])
            assert image.shape == (generator.matrix_size, generator.matrix_size)
            assert generator.min_shapes <= sample["num_shapes"] <= generator.max_shapes


def test_generation_is_reproducible_from_a_seed():
    config = DatasetConfigLoader().load_config(1, 1).test_set_config
    _, first = small_sample(config, seed=7)
    _, second = small_sample(config, seed=7)
    for key in first:
        assert np.array_equal(first[key]["image"], second[key]["image"])
        assert first[key]["num_shapes"] == second[key]["num_shapes"]


@pytest.mark.parametrize("model_id", MODELS)
def test_model_forward_and_backward(model_id):
    _, data = small_sample(DatasetConfigLoader().load_config(1, 1).test_set_config, seed=0)
    dataset = BinaryMatrixDataset(data=list(data.values()), transform=standard_test_transform)
    images, labels = next(iter(torch.utils.data.DataLoader(dataset, batch_size=8)))
    model = ModelLoader(model_id, device="cpu").load_untrained_model(device="cpu")
    output = model(images).squeeze(-1)
    assert output.shape == labels.shape
    loss = torch.nn.functional.mse_loss(output, labels)
    loss.backward()
    assert torch.isfinite(loss)
