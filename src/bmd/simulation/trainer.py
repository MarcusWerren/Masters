import os
import numpy as np
import torch
import matplotlib.pyplot as plt
from tqdm import tqdm
from typing import List, Dict, Any
import json

from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

from .recorder import Recorder
from ..models import ModelLoader

from ..schemas.record_schemas import AllRecord, TrainRecord, TestRecord, ValidRecord
from ..schemas.model_schemas import (
    LoadCheckpointSchema,
    SaveCheckpointSchema,
    CheckpointSchema,
    checkpoint_types
)

class Trainer:
    def __init__(
        self, 
        model, 
        criterion, 
        optimizer,
        recorder: Recorder,
        model_loader: ModelLoader = None,
        device: str = "mps" if torch.cuda.is_available() else "cpu",
        save_results: bool = True,
        save_model: bool = False,
        
    ) -> None:
        self.model = model
        self.criterion = criterion
        self.optimizer = optimizer
        self.recorder = recorder
        self.model_loader = model_loader
        self.device = device
        self.save_results = save_results
        self.save_model = save_model
        
        self.model.to(self.device)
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
        """
            Get pairs of predicted and true values for visualization.
                returns: list
                    format: [[predicted, true], ...]
        """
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
                pairs.append((round(o.item(), precision), round(l.item(), precision)))
        else:
            # If no rounding is requested, return raw outputs and labels
            for o, l in zip(outputs, labels):
                pairs.append((o.item(), l.item()))

        return pairs

    def train_epoch(self, data_loader, epoch) -> Dict[str, float]:
        """Train for one epoch and return metrics."""
        self.model.train()
        epoch_loss = 0.0
        epoch_accuracy = 0.0
        epoch_mae = 0.0
        num_batches = len(data_loader)
        
        ittr_count = 1
        pbar = tqdm(data_loader, desc="Training")
        for samples, labels in pbar:
            samples = samples.to(self.device)
            labels = labels.to(self.device)
            
            self.optimizer.zero_grad()
            outputs = self.model(samples).squeeze()
            loss = self.criterion(outputs, labels)
            loss.backward()
            self.optimizer.step()
                
            batch_accuracy = self.calculate_accuracy(outputs.clone(), labels)
            batch_mae = self.calculate_mae(outputs.clone(), labels)
            
            epoch_loss += loss.item()
            epoch_accuracy += batch_accuracy
            epoch_mae += batch_mae
                   
            # Update progress bar
            pbar.set_postfix({
                'loss': f"{epoch_loss/ittr_count:.4f}",
                'acc': f"{epoch_accuracy/ittr_count:.2f}%",
                'mae': f"{epoch_mae/ittr_count:.4f}"
            })

            if self.save_results:
                # Record training data
                record = TrainRecord(
                    epoch=epoch + 1,
                    step=ittr_count,
                    loss=loss.item(),
                    accuracy=batch_accuracy,
                    mae=batch_mae,
                    predictions=self.get_output_label_pairs(outputs.clone(), labels, precision=2)
                )
                self.recorder.record_update_step(record, record_type='train')

            ittr_count += 1

        # Calculate epoch averages
        metrics = {
            'loss': epoch_loss / num_batches,
            'accuracy': epoch_accuracy / num_batches,
            'mae': epoch_mae / num_batches
        }
        
        return metrics

    def valid_epoch(self, data_loader, epoch) -> Dict[str, Any]:
        """Evaluate model on validation set."""
        self.model.eval()
        epoch_loss = 0.0
        epoch_accuracy = 0.0
        epoch_mae = 0.0
        num_batches = len(data_loader)
        
        ittr_count = 1
        pbar = tqdm(data_loader, desc="Validating")
        with torch.no_grad():
            for samples, labels in pbar:
                samples = samples.to(self.device)
                labels = labels.to(self.device)
                
                outputs = self.model(samples).squeeze()
                loss = self.criterion(outputs, labels)
                
                batch_accuracy = self.calculate_accuracy(outputs.clone(), labels)
                batch_mae = self.calculate_mae(outputs.clone(), labels)
                
                epoch_loss += loss.item()
                epoch_accuracy += batch_accuracy
                epoch_mae += batch_mae
                       
                # Update progress bar
                pbar.set_postfix({
                    'loss': f"{epoch_loss/ittr_count:.4f}",
                    'acc': f"{epoch_accuracy/ittr_count:.2f}%",
                    'mae': f"{epoch_mae/ittr_count:.4f}"
                })

                if self.save_results:
                    # Record evaluation data
                    record = ValidRecord(
                        epoch=epoch + 1,
                        step=ittr_count,
                        loss=loss.item(),
                        accuracy=batch_accuracy,
                        mae=batch_mae,
                        predictions=self.get_output_label_pairs(outputs.clone(), labels, precision=2)
                    )
                    self.recorder.record_update_step(record, record_type='valid')

                ittr_count += 1

        # Calculate epoch averages
        metrics = {
            'loss': epoch_loss / num_batches,
            'accuracy': epoch_accuracy / num_batches,
            'mae': epoch_mae / num_batches,
        }
            
        return metrics

    def save_checkpoint(self, epoch: int, metrics: Dict[str, float], checkpoint_type: checkpoint_types = 'last') -> None:
        """Save model checkpoint."""
        self.model_loader.save_model(
            checkpoint=CheckpointSchema(
                exp=self.recorder.exp,
                sub_exp=self.recorder.sub_exp,
                sim_num=self.recorder.simulation_number,
                epoch=epoch,
                checkpoint_type=checkpoint_type,
                model_id=self.recorder.model_id,
                model_state_dict=self.model.state_dict(),
                model_configuration=self.model_loader.get_model_config().model_dump(),
                optimizer_state_dict=self.optimizer.state_dict() if self.optimizer else None,
                metrics=metrics
            ),
            save_to=SaveCheckpointSchema(
                exp=self.recorder.exp,
                sub_exp=self.recorder.sub_exp,
                sim_num=self.recorder.simulation_number,
                model_id=self.recorder.model_id,
                checkpoint_type=checkpoint_type
            ),
            checkpoint_type=checkpoint_type
        )
    
    def load_checkpoint(self, checkpoint_type: str, load_from: LoadCheckpointSchema) -> Dict:
        """Load model checkpoint and return the epoch number."""
        return self.model_loader.load_checkpoint(
            model=self.model,
            load_from=load_from,
            device=self.device
        )

    
    def train(
        self, 
        train_loader, 
        val_loader, 
        num_epochs: int = 100,
        patience: int = 20,
        checkpoint_freq: int = 5,
        verbose: bool = True
    ) -> Dict[str, List[float]]:
        """Train the model with early stopping and checkpointing."""
        print('=' * 50)
        print('Starting Training:')
        print('=' * 50)
        
        history = {
            'train_loss': [],
            'val_loss': [],
            'train_accuracy': [],
            'val_accuracy': [],
            'train_mae': [],
            'val_mae': []
        }
        
        best_val_loss = float('inf')
        patience_counter = 0
        model_was_saved = False
        
        for epoch in range(num_epochs):
            print(f"\nEpoch [{epoch+1}/{num_epochs}]")
            
            # Train
            train_metrics = self.train_epoch(train_loader, epoch=epoch)
            
            # Validate
            val_metrics = self.valid_epoch(val_loader, epoch=epoch)
            
            # Record history
            history['train_loss'].append(train_metrics['loss'])
            history['val_loss'].append(val_metrics['loss'])
            history['train_accuracy'].append(train_metrics['accuracy'])
            history['val_accuracy'].append(val_metrics['accuracy'])
            history['train_mae'].append(train_metrics['mae'])
            history['val_mae'].append(val_metrics['mae'])

            # Print epoch summary
            if verbose:
                print(
                    f"Train Loss: {train_metrics['loss']:.4f}, "
                    f"Val Loss: {val_metrics['loss']:.4f}, "
                    f"Train Acc: {train_metrics['accuracy']:.2f}%, "
                    f"Val Acc: {val_metrics['accuracy']:.2f}%, "
                    f"Train MAE: {train_metrics['mae']:.4f}, "
                    f"Val MAE: {val_metrics['mae']:.4f}"
                )
            
            # Save checkpoint periodically
            if (epoch + 1) % checkpoint_freq == 0 and self.save_model:
                self.save_checkpoint(
                    epoch=epoch + 1,
                    metrics=val_metrics,
                    checkpoint_type='last'
                )
                
            # Early stopping
            if val_metrics['loss'] < best_val_loss and self.save_model:
                model_was_saved = True
                best_val_loss = val_metrics['loss']
                patience_counter = 0
                # Save best model
                model_was_saved = True
                self.save_checkpoint(
                    epoch=epoch + 1,
                    metrics=val_metrics,
                    checkpoint_type='best'
                )
                print(f"✅ New best validation loss: {best_val_loss:.4f}")

            else:
                model_was_saved = False
                # patience_counter += 1
                if patience_counter >= patience:
                    print(f"Early stopping after {epoch+1} epochs")
                    break
        
            if self.save_results:
                # Record epoch data
                precision = 5

                record = AllRecord(
                    epoch=epoch + 1,
                    checkpoint=model_was_saved,
                    
                    average_train_loss=round(train_metrics['loss'], precision),
                    average_valid_loss=round(val_metrics['loss'], precision),
                    
                    average_train_accuracy=round(train_metrics['accuracy'], precision),
                    average_valid_accuracy=round(val_metrics['accuracy'], precision),
                    
                    average_train_mae=round(train_metrics['mae'], precision),
                    average_valid_mae=round(val_metrics['mae'], precision)
                )
                self.recorder.record_update_step(record, record_type='all')

        if self.save_model:
            # Save final model state
            self.save_checkpoint(
                epoch=num_epochs,
                metrics=val_metrics,
                checkpoint_type='last'
            )
            print(f"Final model saved after {num_epochs} epochs.")

        print('=' * 50)
        print('Training completed!')
        self.recorder.training_completed()
        print('=' * 50)
        
        return history
    
    def evaluate(self, data_loader, checkpoint_type: checkpoint_types, load_from: dict = None) -> Dict[str, Any]:
        """Evaluate model on test set."""
        self.model.eval()
        epoch_loss = 0.0
        epoch_accuracy = 0.0
        epoch_mae = 0.0
        num_batches = len(data_loader)
        collected_predictions = []
        collected_raw_predictions = []

        if load_from is None:
            load_from = LoadCheckpointSchema(
                exp=self.recorder.exp,
                sub_exp=self.recorder.sub_exp,
                sim_num=self.recorder.simulation_number,
                model_id=self.recorder.model_id,
                checkpoint_type=checkpoint_type
            )

        print(f"Loading checkpoint for evaluation: {load_from}")

        # Load checkpoint if available, this would be the best saved model or the last saved model
        checkpoint = self.load_checkpoint(checkpoint_type, load_from=load_from)

        print('=' * 50)
        print('Starting Evaluation:')
        print(f"Evaluating model with checkpoint type: {checkpoint_type}")
        print(f"Checkpoint is from epoch {checkpoint['epoch']} with metrics:\n{json.dumps(checkpoint['metrics'], indent=4)}")
        print('=' * 50)
        
        ittr_count = 1
        pbar = tqdm(data_loader, desc="Evaluating")
        with torch.no_grad():
            for samples, labels in pbar:
                samples = samples.to(self.device)
                labels = labels.to(self.device)
                
                outputs = self.model(samples).squeeze()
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
                    self.recorder.record_update_step(record, record_type='test')

                ittr_count += 1

        # Calculate epoch averages
        metrics = {
            'loss': epoch_loss / num_batches,
            'accuracy': epoch_accuracy / num_batches,
            'mae': epoch_mae / num_batches,
            'raw_predictions': collected_raw_predictions,
            'predictions': collected_predictions
        }
            
        print('=' * 50)
        print('Evaluation completed!')
        self.recorder.evaluation_completed()
        print('=' * 50)

        return metrics
