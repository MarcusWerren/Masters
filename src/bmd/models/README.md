# Models

Six models map a 32 × 32 QuanGrid image to a single count (a regression output trained with mean
squared error). Five of them share the same convolutional backbone and differ only in the
aggregator that turns the backbone's feature map into the count. The MLP has no convolutional front
end and serves as a baseline.

| Code identifier | Dissertation name | Aggregator | Parameters | File |
|---|---|---|---|---|
| `FFNN` | MLP | None (flattened pixels) | 304,513 | `mlp.py` |
| `CW_CNN` | ConvCAPool | Mean of each channel over all positions | 241,089 | `cnn.py` |
| `SW_CNN` | ConvSAPool | Mean over channels at each position | 241,217 | `cnn.py` |
| `CNN_LSTM` | ConvLSTM | Bidirectional LSTM over patches, final hidden states | 192,769 | `lstm.py` |
| `CNN_tsaLSTM` | ConvLSTM-LA | Bidirectional LSTM over patches, fixed linear readout of every step | 192,834 | `lstm.py` |
| `MiniViT` | ConvViT | Self-attention over patches with a class token | 326,337 | `attention.py` |

The code identifiers are kept because the results folders and checkpoints are named after them.

## Files

| File | Contents |
|---|---|
| `components.py` | The convolutional `Block` and the shared `BackBone` |
| `mlp.py`, `cnn.py`, `lstm.py`, `attention.py` | The six architectures |
| `loaders.py` | `ModelLoader`, which builds a model from its identifier and saves and loads checkpoints |

The settings of each architecture (number of backbone blocks, pooling, hidden sizes, patch size and
so on) are in `src/bmd/config/model_configs.py`. The two pooling models use four backbone blocks and
the others use three, which keeps every model between 192K and 326K parameters.

## Usage

```python
from src.bmd.models.loaders import ModelLoader

model = ModelLoader("CNN_LSTM").load_untrained_model()

# The run with the lowest loss at its best checkpoint, searched over
# results/exp1/exp1-1/CNN_LSTM/checkpoints/sim_1 to sim_10
loader = ModelLoader("CNN_LSTM")
model, checkpoint, run = loader.load_best_model_from_simulations(
    exp=1, sub_exp=1, num_simulations=10, metric_key="loss"
)
```
