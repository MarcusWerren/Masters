from pydantic import BaseModel, Field


class SimulationConfig(BaseModel):
    num_simulations: int = Field(5, description="Number of simulations to run")
    num_epochs: int = Field(50, description="Number of training epochs")
    batch_size: int = Field(256, description="Batch size for training")
    learning_rate: float = Field(0.001, description="Learning rate for training")
    early_stopping_patience: int = Field(50, description="Early stopping patience")
    optimizer: str = Field("adam", description="Optimizer to use for training")
    loss_function: str = Field("mean_squared_error", description="Loss function to use for training")


class ExperimentConfig(BaseModel):
    """
    Base configuration for experiments.
    """
    experiment_name: str = Field(..., description="Name of the experiment")
    sub_experiment: int = Field(..., description="Sub-experiment number")
    simulation_config: SimulationConfig = Field(
        default_factory=SimulationConfig,
        description="Configuration for the simulation parameters"
    )
    model_list: list[str] = Field(
        default_factory=lambda: [
            'FFNN', # 0
            'SW_CNN', # 1
            'CW_CNN', # 2
            'CNN_LSTM', # 3
            'CNN_tsaLSTM', # 4
            'MiniViT', # 5
        ],
        description="List of models to be used in the experiment"
    )

    def get_model_ids(self):
        """
        Get the model IDs from the model list.
        
        :return: A list of model IDs.
        """
        return [model for model in self.model_list]
    



