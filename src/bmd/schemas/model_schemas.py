from pydantic import BaseModel, Field
from typing import Literal, Dict, Any, Optional

checkpoint_types = Literal['best', 'last']

class LoadCheckpointSchema(BaseModel):
    exp: int = Field(..., description="Experiment number.")
    sub_exp: int = Field(..., description="Sub-experiment number.")
    model_id: str = Field(..., description="Model ID.")
    sim_num: int = Field(..., description="Simulation number.")
    checkpoint_type: checkpoint_types = Field(..., description="Checkpoint type.")

class SaveCheckpointSchema(BaseModel):
    exp: int = Field(..., description="Experiment number.")
    sub_exp: int = Field(..., description="Sub-experiment number.")
    model_id: str = Field(..., description="Model ID.")
    sim_num: int = Field(..., description="Simulation number.")
    checkpoint_type: checkpoint_types = Field(..., description="Checkpoint type.")

class CheckpointSchema(BaseModel):
    # Experiment identification
    exp: int = Field(..., description="Experiment number.")
    sub_exp: int = Field(..., description="Sub-experiment number.")
    sim_num: int = Field(..., description="Simulation number.")
    epoch: int = Field(..., description="Epoch number.")
    checkpoint_type: checkpoint_types = Field(..., description="Checkpoint type (e.g., 'best', 'last').")

    # Model information
    model_id: str = Field(..., description="Model ID.")
    model_state_dict: Dict[str, Any] = Field(..., description="Model state dictionary.")
    model_configuration: Dict[str, Any] = Field(..., description="Model configuration.")
    optimizer_state_dict: Optional[Dict[str, Any]] = Field(None, description="Optimizer state dictionary.")
    
    # Training metrics
    metrics: Dict[str, Any] = Field(..., description="Metrics dictionary.")