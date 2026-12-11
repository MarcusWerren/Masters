import torch
import torch.nn as nn
import torch.nn.functional as F

from .components import BackBone, SelfAttentionBlock


class SW_CNN(nn.Module):
    """Spatial-wise CNN model"""

    model_id = 'SW_CNN'
    model_name = 'ConvNet /w Spatial Pooling' # or 'ConvNet_SpatialPooling'

    def __init__(self, num_blocks: int = 3, batch_norm: bool = False, conv_pooling: list = [True, False, False]):
        super().__init__()

        assert num_blocks == len(conv_pooling), f"num_blocks ({num_blocks}) must match the length of conv_pooling ({len(conv_pooling)})"
        assert num_blocks >= 1 and num_blocks <= 4, f"num_blocks must be between 1 and 4, got {num_blocks}"

        self.backbone = BackBone(
            num_blocks=num_blocks,
            batch_norm=batch_norm,
            conv_pooling=conv_pooling
        )

        channel_size, feature_height, feature_width = self.backbone.get_output_size()


        # self.channel_flatten = nn.Conv2d(
        #     in_channels=channel_size,
        #     out_channels=1,
        #     kernel_size=(1, 1),
        #     stride=1,
        #     padding=0
        # )
        # self.channel_flatten = nn.AdaptiveAvgPool3d((1, feature_height, feature_width))
        self.mlp = nn.Sequential(
            nn.Linear(feature_height*feature_width, 1)
        )

    def forward(self, x: torch.Tensor, view=False) -> torch.Tensor:
        conv_out = self.backbone(x)
        # flattened_features = self.channel_flatten(conv_out)
        flattened_features = torch.mean(conv_out, dim=1, keepdim=True)
        feature_vector = flattened_features.view(flattened_features.size(0), -1)
        output = self.mlp(feature_vector)
        
        if view:
            return {
                'output': output,
                'conv_out': conv_out,
                'flattened_features': flattened_features,
                'feature_vector': feature_vector
            }
        else:
            return output
    
class CW_CNN(nn.Module):
    """Channel-wise CNN model"""

    model_id = 'CW_CNN'
    model_name = 'ConvNet /w Channel Pooling'  # or 'ConvNet_ChannelPooling'

    def __init__(self, num_blocks: int = 3, batch_norm: bool = False, conv_pooling: list = [True, False, False]):
        super().__init__()

        assert num_blocks == len(conv_pooling), f"num_blocks ({num_blocks}) must match the length of conv_pooling ({len(conv_pooling)})"
        assert num_blocks >= 1 and num_blocks <= 4, f"num_blocks must be between 1 and 4, got {num_blocks}"

        self.backbone = BackBone(
            num_blocks=num_blocks,
            batch_norm=batch_norm,
            conv_pooling=conv_pooling
        )

        channel_size, feature_height, feature_width = self.backbone.get_output_size()

        self.adaptive_pooling = nn.AdaptiveAvgPool2d((1, 1))

        self.mlp = nn.Sequential(
            nn.Linear(channel_size, 1)
        )

    def forward(self, x: torch.Tensor, view=False) -> torch.Tensor:
        conv_out = self.backbone(x)

        pooled_features =  self.adaptive_pooling(conv_out)

        pooled_features = pooled_features.view(pooled_features.size(0), -1)  # Flatten the pooled features

        output = self.mlp(pooled_features)
        
        if view:
            return {
                'output': output,
                'pooled_features': pooled_features,
                'conv_out': conv_out,
            }
        else:
            return output

class AttnCNN(nn.Module):
    """CNN backbone with self-attention for feature aggregation"""

    model_id = 'AttnCNN'

    def __init__(self, hidden_size: int = 256, num_blocks: int = 3, batch_norm: bool = False, conv_pooling: list = [True, False, False], global_pool: bool = True):
        super().__init__()

        self.global_pool = global_pool

        assert num_blocks == len(conv_pooling), f"num_blocks ({num_blocks}) must match the length of conv_pooling ({len(conv_pooling)})"
        assert num_blocks >= 1 and num_blocks <= 4, f"num_blocks must be between 1 and 4, got {num_blocks}"

        self.backbone = BackBone(
            num_blocks=num_blocks,
            batch_norm=batch_norm,
            conv_pooling=conv_pooling
        )

        channel_size, feature_height, feature_width = self.backbone.get_output_size()

        # Self-attention is applied after the backbone features
        self.self_attention = SelfAttentionBlock(channel_size)
        
        # Optional: Add layer norm after attention for better stability
        # self.attention_norm = nn.LayerNorm([channel_size, feature_height, feature_width])

        if global_pool:
            self.global_pooling = nn.AdaptiveAvgPool2d((1, 1))
            self.mlp = nn.Sequential(
                nn.Linear(channel_size, 1)
            )

        else:
            mlp_input_layer_size = channel_size * feature_height * feature_width
            self.mlp = nn.Sequential(
                nn.Linear(mlp_input_layer_size, hidden_size),
                nn.ReLU(inplace=True),
                nn.Linear(hidden_size, 1)
            )

    def forward(self, x: torch.Tensor, view=False) -> torch.Tensor:
        # Extract features from backbone
        conv_out = self.backbone(x)
        
        # Apply self-attention to learn spatial relationships
        # This allows the model to focus on relevant spatial locations
        attended_features = self.self_attention(conv_out)
        
        # Optional: Apply normalization after attention
        # attended_features = self.attention_norm(attended_features)

        if self.global_pool:
            # Global pooling aggregates attended features across spatial dimensions
            # The attention helps weight important regions before pooling
            pooled_feature_vector = self.global_pooling(attended_features)
            output = self.mlp(pooled_feature_vector.view(pooled_feature_vector.size(0), -1))
        else:
            # Flatten attended features for fully connected layers
            attended_features_flat = attended_features.view(attended_features.size(0), -1)
            output = self.mlp(attended_features_flat)
        
        if view:
            return {
                'output': output,
                'conv_out': conv_out,
                'attended_features': attended_features,
                'pooled_feature_vector': pooled_feature_vector if self.global_pool else None
            }
        else:
            return output

