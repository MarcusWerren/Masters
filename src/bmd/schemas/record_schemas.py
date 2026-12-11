from pydantic import BaseModel
from typing import List, Dict, Optional, Union, Literal


record_types = Literal['train', 'valid', 'test', 'all']


class AllRecord(BaseModel):
    epoch: int
    checkpoint: bool

    average_train_loss: float
    average_valid_loss: float
    
    average_train_accuracy: float
    average_valid_accuracy: float
    
    average_train_mae: float
    average_valid_mae: float


class TrainRecord(BaseModel):
    epoch: int
    step: int
    
    loss: float
    accuracy: float
    mae: float

    predictions: List[List[Union[int, float]]]
    

class ValidRecord(BaseModel):
    epoch: int
    step: int
    
    loss: float
    accuracy: float
    mae: float

    predictions: List[List[Union[int, float]]]


class TestRecord(BaseModel):
    step: int
    
    loss: float
    accuracy: float
    mae: float

    predictions: List[List[Union[int, float]]]
