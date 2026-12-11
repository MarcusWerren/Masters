import torch
import torch.nn as nn
import torch.nn.functional as F

from .components import BackBone


class MiniViT(nn.Module):

    model_id = 'MiniViT'

    def __init__(
        self,
        num_blocks: int = 3,
        batch_norm: bool = False,
        conv_pooling: list = [True, False, False],
        patch_size: int = 4,
        emb_dim: int = 64,
        depth: int = 4,
        num_heads: int = 4,
        mlp_dim: int = 128,
    ):
        super().__init__()
        
        img_size = 32 // 2
        self.patch_size = patch_size
        num_patches = (img_size // patch_size) ** 2

        self.backbone = BackBone(
            num_blocks=num_blocks,  # Number of convolutional blocks
            batch_norm=batch_norm,  # Use batch normalization
            conv_pooling=conv_pooling  # Apply pooling in all blocks
        )

        channel_size, H_prime, W_prime = self.backbone.get_output_size()

        # 1) Patch embedding: flatten each (1, P, P) patch to a vector and linearly project.
        self.patch_embed = nn.Conv2d(
            channel_size,
            emb_dim,
            kernel_size=patch_size,
            stride=patch_size
        )  # -> [B, emb_dim, H/P, W/P]
        # we will flatten spatial dims to sequence.

        # 2) Learnable class token
        self.cls_token = nn.Parameter(torch.zeros(1, 1, emb_dim))

        # 3) Positional embeddings (for cls + all patches)
        self.pos_embed = nn.Parameter(torch.zeros(1, 1 + num_patches, emb_dim))


        # 4) Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=emb_dim,
            nhead=num_heads,
            dim_feedforward=mlp_dim,
            activation='gelu',
            # batch_first=True  # Use batch first for easier integration with Conv2d output
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=depth)

        # 5) Regression head
        self.regressor = nn.Linear(emb_dim, 1)


    def forward(self, x: torch.Tensor, view=False) -> torch.Tensor:
        B = x.size(0)

        conv_out = self.backbone(x)  # [B, channel_size, H', W']

        # 1) Patch embed
        patches = self.patch_embed(conv_out)  # [B, emb_dim, H/P, W/P]
        patches = patches.flatten(2)         # [B, emb_dim, num_patches]
        patches = patches.transpose(1, 2)    # [B, num_patches, emb_dim]

        # 2) Prepend class token
        cls_tokens = self.cls_token.expand(B, -1, -1)  # [B, 1, emb_dim]
        patches_w_cls_tokens = torch.cat((cls_tokens, patches), dim=1)          # [B, 1+num_patches, emb_dim]

        # 3) Add positional embedding
        patches_w_pos_embedding = patches_w_cls_tokens + self.pos_embed

        # 4) Transformer expects [seq_len, batch, emb_dim]
        patches_w_pos_embedding = patches_w_pos_embedding.transpose(0, 1)  # [1+num_patches, B, emb_dim]
        attended_features = self.transformer_encoder(patches_w_pos_embedding)
        attended_features = attended_features.transpose(0, 1)  # [B, 1+num_patches, emb_dim]

        # 5) Take cls token, normalize, and regress
        cls_out = attended_features[:, 0, :]        # [B, emb_dim]
        output = self.regressor(cls_out)  # [B, 1]
        
        if view:
            return {
                'output': output,
                'conv_out': conv_out,
                'patches': patches,
                'attended_features': attended_features,
                'cls_out': cls_out
            }
        else:
            return output