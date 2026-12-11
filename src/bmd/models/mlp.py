import torch
import torch.nn as nn
import torch.nn.functional as F

class FFNN(nn.Module):
    model_id = 'FFNN'
    model_name = 'Feedforward Neural Network'  # or 'MLP'

    def __init__(self,
        input_shape=(32, 32),         # Allow 1D or 2D input; can adapt as needed.
        hidden_dims=(256, 256, 256),  # Arbitrary hidden layer architecture.
        output_dim=1,
        activation=nn.ReLU,
        dropout_p=0.2,                # Dropout for regularization
        use_batchnorm=True
    ):          # Optionally use BatchNorm
        super().__init__()
        
        # Compute input feature size (flattened)
        input_dim = 1
        for d in input_shape:
            input_dim *= d

        layers = [nn.Flatten()]
        prev_dim = input_dim

        for idx, h_dim in enumerate(hidden_dims):
            layers.append(nn.Linear(prev_dim, h_dim))
            if use_batchnorm:
                # layers.append(nn.BatchNorm1d(h_dim))
                layers.append(nn.LayerNorm(h_dim))
            layers.append(activation(inplace=True) if idx < len(hidden_dims)-1 else activation())
            # layers.append(nn.Dropout(dropout_p))
            prev_dim = h_dim

        self.feature_extractor = nn.Sequential(*layers)
        self.output_head = nn.Linear(prev_dim, output_dim)
        self._init_weights()

    def _init_weights(self):
        # Improved initialization (He initialization for ReLU activations)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x, view=False) -> torch.Tensor:
        features = self.feature_extractor(x)
        output = self.output_head(features)
        if view:
            return {
                'output': output,
                'feature_vector': features
            }
        else:
            return output