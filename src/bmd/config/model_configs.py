from pydantic import BaseModel
from typing import List, Tuple

class FFNNConfig(BaseModel):
    input_shape: Tuple[int, int] = (32, 32)
    hidden_dims: Tuple[int, ...] = (256, 128, 64)
    output_dim: int = 1
    dropout_p: float = 0.0
    use_batchnorm: bool = True

class SW_CNNConfig(BaseModel):
    num_blocks: int = 4
    batch_norm: bool = True
    conv_pooling: Tuple[bool, ...] = (True, False, False, False)

class CW_CNNConfig(BaseModel):
    num_blocks: int = 4
    batch_norm: bool = True
    conv_pooling: Tuple[bool, ...] = (True, False, False, False)

class CNN_LSTMConfig(BaseModel):
    num_blocks: int = 3
    batch_norm: bool = True
    conv_pooling: Tuple[bool, ...] = (True, False, False)
    hidden_size: int = 64
    patch_size: int = 2
    bidirectional: bool = True
    
class CNN_tsaLSTMConfig(BaseModel):
    num_blocks: int = 3
    batch_norm: bool = True
    conv_pooling: Tuple[bool, ...] = (True, False, False)
    hidden_size: int = 64
    patch_size: int = 2
    bidirectional: bool = True

class MiniViTConfig(BaseModel):
    num_blocks: int = 3
    batch_norm: bool = True
    conv_pooling: Tuple[bool, ...] = (True, False, False)
    patch_size: int = 4
    emb_dim: int = 64
    depth: int = 4
    num_heads: int = 4
    mlp_dim: int = 64