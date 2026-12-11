import torch
import torch.nn as nn

from .components import BackBone

class CNN_LSTM(nn.Module):
    """CNN backbone with LSTM for time-step aggregation using final hidden states"""
    model_id = 'CNN_LSTM'
    model_name = 'ConvNet /w LSTM'  # or 'ConvLSTM'

    def __init__(self, num_blocks: int = 3, batch_norm: bool = True, conv_pooling: list = [True, False, False], hidden_size: int = 64, patch_size: int = 2, bidirectional: bool = True):
        super().__init__()


        assert num_blocks == len(conv_pooling), f"num_blocks ({num_blocks}) must match the length of conv_pooling ({len(conv_pooling)})"
        assert num_blocks >= 1 and num_blocks <= 4, f"num_blocks must be between 1 and 4, got {num_blocks}"


        self.backbone = BackBone(num_blocks=num_blocks, batch_norm=batch_norm, conv_pooling=conv_pooling)

        channel_size, feature_height, feature_width = self.backbone.get_output_size()

        self.unfold = nn.Unfold(kernel_size=patch_size, stride=patch_size, padding=0)

        self.linear_embedding = nn.Sequential(
            nn.Linear(channel_size * patch_size * patch_size, out_features=hidden_size),
            nn.LayerNorm(hidden_size)  # Optional normalization layer
        )

        if bidirectional:
            output_head_input_size = hidden_size * 2
        else:
            output_head_input_size = hidden_size

        self.lstm = nn.LSTM(
            input_size=hidden_size,  # Adjusted for the output size of the last conv block
            hidden_size=hidden_size,
            num_layers=1,
            batch_first=True,
            bidirectional=bidirectional
        )
        self.mlp = nn.Sequential(
            nn.Linear(output_head_input_size, 1)
        )


    def forward(self, x: torch.Tensor, view=False) -> torch.Tensor:
        conv_out = self.backbone(x) # Flatten the output for MLP input

        # use unfold to convert the 4D tensor to 3D for LSTM
        patches = self.unfold(conv_out)  # Shape: (batch_size, channels * kernel_size * kernel_size, L)
        patches = patches.permute(0, 2, 1)

        embeddings = self.linear_embedding(patches)  # Shape: (batch_size, L, hidden_size)

        lstm_steps, (h_n, _) = self.lstm(embeddings)
        latent_vector = h_n.permute(1, 0, 2)
        latent_vector = latent_vector.reshape(latent_vector.size(0), -1)  # Flatten the output for MLP input

        output = self.mlp(latent_vector)

        if view:
            return {
                'output': output,
                'conv_out': conv_out,
                'embeddings': embeddings,
                'lstm_out': lstm_steps,
                'latent_vector': latent_vector
            }
        else:
            return output

class CNN_tsaLSTM(nn.Module):
    """CNN backbone with LSTM for time-step aggregation using linear attention on time steps"""
    model_id = 'CNN_tsaLSTM'
    model_name = 'ConvNet /w LSTM + Attention'  # or 'ConvLSTM_Attn' 

    def __init__(self, num_blocks: int = 3, batch_norm: bool = True, conv_pooling: list = [True, False, False], hidden_size: int = 64, patch_size: int = 2, bidirectional: bool = True):
        super().__init__()

        assert num_blocks == len(conv_pooling), f"num_blocks ({num_blocks}) must match the length of conv_pooling ({len(conv_pooling)})"
        assert num_blocks >= 1 and num_blocks <= 4, f"num_blocks must be between 1 and 4, got {num_blocks}"


        self.backbone = BackBone(num_blocks=num_blocks, batch_norm=batch_norm, conv_pooling=conv_pooling)
        
        self.unfold = nn.Unfold(kernel_size=patch_size, stride=patch_size, padding=0)

        channel_size, feature_height, feature_width = self.backbone.get_output_size()

        self.linear_embedding = nn.Sequential(
            nn.Linear(channel_size * patch_size * patch_size, out_features=hidden_size),
            nn.LayerNorm(hidden_size)  # Optional normalization layer
        )

        if bidirectional:
            linear_attention_input_size = hidden_size * 2
        else:
            linear_attention_input_size = hidden_size

        self.lstm = nn.LSTM(
            input_size=hidden_size,  # Adjusted for the output size of the last conv block
            hidden_size=hidden_size,
            num_layers=1,
            batch_first=True,
            bidirectional=bidirectional
        )

        self.linear_attention = nn.Linear(linear_attention_input_size, 1)

        self.mlp = nn.Sequential(
            nn.Linear(64, 1)
        )


    def forward(self, x: torch.Tensor, view=False) -> torch.Tensor:
        conv_out = self.backbone(x) # Flatten the output for MLP input

        # use unfold to convert the 4D tensor to 3D for LSTM
        patches = self.unfold(conv_out)  # Shape: (batch_size, channels * kernel_size * kernel_size, L)
        patches = patches.permute(0, 2, 1)

        embeddings = self.linear_embedding(patches)  # Shape: (batch_size, L, hidden_size)

        lstm_out, (h_n, _) = self.lstm(embeddings)

        attended_features = self.linear_attention(lstm_out)  # Apply linear attention
        flattened_attended_features = attended_features.reshape(attended_features.size(0), -1)

        output = self.mlp(flattened_attended_features)
        
        if view:
            return {
                'output': output,
                'conv_out': conv_out,
                'embeddings': embeddings,
                'lstm_out': lstm_out,
                'attended_features': flattened_attended_features
            }
        else:
            return output
    