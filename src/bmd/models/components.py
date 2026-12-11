import torch
import torch.nn as nn
import torch.nn.functional as F


class Block_weird(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1, batch_norm=False, pooling=True):

        super(Block, self).__init__()
        layers = [
            nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, stride=stride, padding=padding),
            nn.ReLU(inplace=True)
        ]
        if pooling:
            layers.append(nn.MaxPool2d(kernel_size=2, stride=2, padding=0))
        if batch_norm:
            layers.append(nn.BatchNorm2d(out_channels))

        self.block = nn.Sequential(*layers)

    def forward(self, x):
        return self.block(x)
    
class Block(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1, batch_norm=False, activation=True, pooling=True):

        super(Block, self).__init__()
        layers = [
            nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, stride=stride, padding=padding)
        ]
        
        if batch_norm:
            layers.append(nn.BatchNorm2d(out_channels))
        
        if activation:
            layers.append(nn.ReLU(inplace=True))

        if pooling:
            layers.append(nn.MaxPool2d(kernel_size=2, stride=2, padding=0))
            
        self.block = nn.Sequential(*layers)

    def forward(self, x):
        return self.block(x)

class BackBone(nn.Module):
    def __init__(self, num_blocks: int = 3, batch_norm: bool = False, conv_pooling: list = [True, True, True, True]):
        super().__init__()

        if num_blocks > 4:
            raise ValueError(f"num_blocks must be between 1 and 4, got {num_blocks}")

        self.features = nn.Sequential()
        channel_sizes = [32, 64, 128, 128]
        base_feature_sizes = [32, 16, 8, 4]
        previous_channel_size = 1  # Starting with grayscale input
        previous_base_feature_size = 32  # Starting with 32x32 input size

        for i in range(num_blocks):
            self.channel_size = channel_sizes[i]
            
            # Special case for block 3 (index 2) which has activation=True
            # activation = True if i == 2 else False
            activation = True
            
            self.features.add_module(
                f'conv{i+1}',
                Block(
                    in_channels=previous_channel_size,
                    out_channels=self.channel_size,
                    batch_norm=batch_norm,
                    activation=activation,
                    pooling=conv_pooling[i]
                )
            )
            
            # Update feature size based on base size and pooling
            if conv_pooling[i]:
                previous_base_feature_size = previous_base_feature_size // 2
            self.feature_size =  previous_base_feature_size
            
            # Update for next iteration
            previous_channel_size = self.channel_size
        
    def get_output_size(self):
        """
        Returns the output size of the feature map after all convolutional blocks.
        The output size is [channel_size, H', W'] where H' and W' depend on the pooling layers.
        """
        return self.channel_size, self.feature_size, self.feature_size
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: [B, in_channels, 32, 32]
        returns: [B, channel_size, H', W'] (features)
        """
        x = self.features(x)
        return x


class SelfAttentionBlock(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        """
        Based on SAGAN paper
        """
        self.query = nn.Conv2d(in_channels, in_channels//4, kernel_size=1)
        self.key = nn.Conv2d(in_channels, in_channels//4, kernel_size=1)
        self.value = nn.Conv2d(in_channels, in_channels, kernel_size=1)
        # self.gamma = nn.Parameter(torch.zeros(1))
        self.gamma = nn.Parameter(torch.ones(1) * 0.2)  # Start at 0.1 instead of 0

        
    def forward(self, x):
        batch_size, C, width, height = x.size()

        proj_query = self.query(x).view(batch_size, -1, width*height).permute(0, 2, 1)
        proj_key = self.key(x).view(batch_size, -1, width*height)

        # print(proj_query.size(), proj_key.size())

        energy = torch.bmm(proj_query, proj_key)
        attention = F.softmax(energy, dim=-1)
        proj_value = self.value(x).view(batch_size, -1, width*height)

        out = torch.bmm(proj_value, attention.permute(0, 2, 1))
        out = out.view(batch_size, C, width, height)
        return self.gamma * out + x