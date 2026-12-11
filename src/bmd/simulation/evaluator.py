import os
import numpy as np
import torch
import matplotlib.pyplot as plt
from tqdm import tqdm
from typing import List, Dict, Any
import json

from ..utils.io import write_jsonl, load_json, save_json
from ..utils.utils import resolve_experiments_path
from ..schemas.record_schemas import TestRecord
from ..schemas.model_schemas import checkpoint_types

class Evaluator:
    def __init__(
        self,
        criterion, 
        device: str = "mps" if torch.cuda.is_available() else "cpu",
        save_results: bool = True,
        
    ) -> None:
        self.criterion = criterion
        self.device = device
        self.save_results = save_results
        
        print(f"Using device: {self.device}")

    def calculate_accuracy(self, outputs: torch.Tensor, labels: torch.Tensor) -> float:
        """Calculate accuracy by rounding predictions to nearest integer."""
        # For counting tasks, we consider a prediction correct if it's within 0.5 of the true value
        rounded_outputs = torch.round(outputs)
        correct = (rounded_outputs == labels).float()
        accuracy = correct.mean().item() * 100
        return accuracy

    def calculate_mae(self, outputs: torch.Tensor, labels: torch.Tensor) -> float:
        """Calculate Mean Absolute Error."""
        return torch.abs(outputs - labels).mean().item()

    def get_output_label_pairs(self, outputs: torch.Tensor, labels: torch.Tensor, round_values:bool = False, precision: int = None) -> List[List[int]]:
        pairs = []
        if round_values:
            # If rounding is requested, round the outputs to nearest integer
            outputs = torch.round(outputs)
            for o, l in zip(outputs, labels):
                pairs.append((o.int().item(), l.int().item()))

        elif precision:
            # If precision is specified, round the outputs to the given precision
            # outputs = torch.round(outputs * (10 ** precision)) / (10 ** precision)
            for o, l in zip(outputs, labels):
                # pairs.append((o.item(), l.item()))
                pairs.append([round(o.item(), precision), round(l.item(), precision)])
        else:
            # If no rounding is requested, return raw outputs and labels
            for o, l in zip(outputs, labels):
                pairs.append([o.item(), l.item()])

        return pairs

    def load_checkpoint(self, model, checkpoint_type, load_from: dict) -> Dict:
        """Load model checkpoint and return the epoch number."""
        
        path = ""

        exp = load_from.get('exp', None)
        sub_exp = load_from.get('sub_exp', None)
        model_id = load_from.get('model_id', None)
        sim_num = load_from.get('sim_num', None)

        load_from_path = resolve_experiments_path(
            f'exp{exp}',
            f'exp{exp}-{sub_exp}',
            f'{model_id}'
        )

        checkpoint_path = os.path.join(load_from_path, 'checkpoints', f'sim_{sim_num}',)

        path = os.path.join(checkpoint_path, f'{checkpoint_type}.pt')

        if not os.path.exists(load_from_path):
            raise FileNotFoundError(f"Checkpoint file {load_from_path} does not exist.")

        print(f"Loading checkpoint from {path}...\n")
        
        checkpoint = torch.load(path, map_location=self.device)
        model.load_state_dict(checkpoint['model_state_dict'])
        
        return checkpoint
    
    def evaluate(self, model, data_loader) -> Dict[str, Any]:
        """Evaluate model on test set."""

        model.to(self.device)
        self.criterion.to(self.device)

        model.eval()
        epoch_loss = 0.0
        epoch_accuracy = 0.0
        epoch_mae = 0.0
        num_batches = len(data_loader)
        collected_predictions = []
        collected_raw_predictions = []
        
        ittr_count = 1
        pbar = tqdm(data_loader, desc="Evaluating")
        with torch.no_grad():
            for samples, labels in pbar:
                samples = samples.to(self.device)
                labels = labels.to(self.device)
                
                outputs = model(samples).squeeze()
                loss = self.criterion(outputs, labels)
                
                batch_accuracy = self.calculate_accuracy(outputs.clone(), labels)
                batch_mae = self.calculate_mae(outputs.clone(), labels)
                prediction_pairs = self.get_output_label_pairs(outputs.clone(), labels, round_values=True)
                raw_prediction_pairs = self.get_output_label_pairs(outputs.clone(), labels, precision=5)
                
                epoch_loss += loss.item()
                epoch_accuracy += batch_accuracy
                epoch_mae += batch_mae
                
                collected_predictions.extend(prediction_pairs)
                collected_raw_predictions.extend(raw_prediction_pairs)
                       
                # Update progress bar
                pbar.set_postfix({
                    'loss': f"{epoch_loss/ittr_count:.4f}",
                    'acc': f"{epoch_accuracy/ittr_count:.2f}%",
                    'mae': f"{epoch_mae/ittr_count:.4f}"
                })

                if self.save_results:
                    # Record evaluation data
                    record = TestRecord(
                        step=ittr_count,
                        loss=loss.item(),
                        accuracy=batch_accuracy,
                        mae=batch_mae,
                        predictions=self.get_output_label_pairs(outputs.clone(), labels, precision=2)
                    )
                    # MARK: record step
                    # self.recorder.record_update_step(record, record_type='test')

                ittr_count += 1

        # Calculate epoch averages
        metrics = {
            'loss': epoch_loss / num_batches,
            'accuracy': epoch_accuracy / num_batches,
            'mae': epoch_mae / num_batches,
            'raw_predictions': collected_raw_predictions,
            'predictions': collected_predictions
        }

        return metrics
