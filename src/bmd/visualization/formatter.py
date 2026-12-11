import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from typing import List, Dict
from datetime import datetime

import os


from ..utils.utils import resolve_experiments_path
from ..utils.io import load_jsonl

class ResultFormatter:
    def __init__(self, exp: int, sub_exp: int):
        self.exp = exp
        self.sub_exp = sub_exp

    ################################################################################
    # Training history plotting methods
    ################################################################################
    @staticmethod
    def plot_loss_over_epochs(
        train_losses,
        valid_losses,
        fig_size=(8, 6),
        title="Loss Over Epochs",
        xlabel="Epoch",
        ylabel="Loss",
        path=None,
        verbose=True
    ):
        """Plot training and validation loss over epochs with mean and standard deviation."""
        assert len(train_losses) == len(valid_losses), "Train and validation losses must have the same length"
        
        plt.figure(figsize=fig_size)
        
        # Process training losses
        train_losses_df = pd.DataFrame(train_losses)
        train_losses_df = train_losses_df.melt(var_name=xlabel, value_name=ylabel, ignore_index=False)
        train_losses_df = train_losses_df.reset_index().rename(columns={'index': 'Run'})
        train_losses_df['Type'] = 'Training'
        
        # Process validation losses
        valid_losses_df = pd.DataFrame(valid_losses)
        valid_losses_df = valid_losses_df.melt(var_name=xlabel, value_name=ylabel, ignore_index=False)
        valid_losses_df = valid_losses_df.reset_index().rename(columns={'index': 'Run'})
        valid_losses_df['Type'] = 'Validation'
        

        # Combine dataframes
        combined_df = pd.concat([train_losses_df, valid_losses_df], ignore_index=True)
        
        # Clean data to avoid inf/null issues
        combined_df = combined_df.replace([np.inf, -np.inf], np.nan).dropna()
        
        # Try seaborn first, fallback to matplotlib if it fails
        seaborn_success = False
        try:
            # Try newer seaborn syntax first
            sns.lineplot(
                data=combined_df,
                x=xlabel,
                y=ylabel,
                hue='Type',
                estimator='mean',
                errorbar='sd'
            )
            seaborn_success = True
        except (TypeError, AttributeError, Exception):
            try:
                # Fall back to older seaborn syntax
                sns.lineplot(
                    data=combined_df,
                    x=xlabel,
                    y=ylabel,
                    hue='Type',
                    estimator='mean',
                    ci='sd'
                )
                seaborn_success = True
            except (TypeError, AttributeError, Exception):
                # Fallback to matplotlib
                train_data = combined_df[combined_df['Type'] == 'Training']
                valid_data = combined_df[combined_df['Type'] == 'Validation']
                
                # Calculate means and std for each epoch
                train_grouped = train_data.groupby(xlabel)[ylabel].agg(['mean', 'std']).reset_index()
                valid_grouped = valid_data.groupby(xlabel)[ylabel].agg(['mean', 'std']).reset_index()
                
                # Plot with error bars
                plt.errorbar(train_grouped[xlabel], train_grouped['mean'], 
                           yerr=train_grouped['std'], label='Training', 
                           marker='o', capsize=3, capthick=1)
                plt.errorbar(valid_grouped[xlabel], valid_grouped['mean'], 
                           yerr=valid_grouped['std'], label='Validation', 
                           marker='s', capsize=3, capthick=1)
                plt.legend()
        
        plt.title(title, fontsize=14)
        plt.xlabel(xlabel, fontsize=12)
        plt.ylabel(ylabel, fontsize=12)
        plt.yscale('log')  # Set y-axis to logarithmic scale
        if not seaborn_success:
            plt.legend(title='Data Type', fontsize=10)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()

        if path:
            plt.savefig(os.path.join(path, f"{title.replace(' ', '_').lower()}.png"), dpi=300)

        if verbose:
            plt.show()
        else:
            plt.close()


    @staticmethod
    def plot_accuracy_over_epochs(
        train_accuracies,
        valid_accuracies,
        fig_size=(8, 6),
        title="Accuracy Over Epochs",
        xlabel="Epoch",
        ylabel="Accuracy",
        path=None,
        verbose=True
    ):
        """Plot training and validation accuracy over epochs with mean and standard deviation."""
        assert len(train_accuracies) == len(valid_accuracies), "Train and validation accuracies must have the same length"

        plt.figure(figsize=fig_size)
        
        # Process training accuracies
        train_df = pd.DataFrame(train_accuracies)
        train_df = train_df.melt(var_name=xlabel, value_name=ylabel, ignore_index=False)
        train_df = train_df.reset_index().rename(columns={'index': 'Run'})
        train_df['Type'] = 'Training'
        
        # Process validation accuracies
        valid_df = pd.DataFrame(valid_accuracies)
        valid_df = valid_df.melt(var_name=xlabel, value_name=ylabel, ignore_index=False)
        valid_df = valid_df.reset_index().rename(columns={'index': 'Run'})
        valid_df['Type'] = 'Validation'
        
        # Combine dataframes
        combined_df = pd.concat([train_df, valid_df], ignore_index=True)
        
        # Clean data to avoid inf/null issues
        combined_df = combined_df.replace([np.inf, -np.inf], np.nan).dropna()
        
        # Try seaborn first, fallback to matplotlib if it fails
        seaborn_success = False
        try:
            # Try newer seaborn syntax first
            sns.lineplot(
                data=combined_df,
                x=xlabel,
                y=ylabel,
                hue='Type',
                estimator='mean',
                errorbar='sd'
            )
            seaborn_success = True
        except (TypeError, AttributeError, Exception):
            try:
                # Fall back to older seaborn syntax
                sns.lineplot(
                    data=combined_df,
                    x=xlabel,
                    y=ylabel,
                    hue='Type',
                    estimator='mean',
                    ci='sd'
                )
                seaborn_success = True
            except (TypeError, AttributeError, Exception):
                # Fallback to matplotlib
                train_data = combined_df[combined_df['Type'] == 'Training']
                valid_data = combined_df[combined_df['Type'] == 'Validation']
                
                # Calculate means and std for each epoch
                train_grouped = train_data.groupby(xlabel)[ylabel].agg(['mean', 'std']).reset_index()
                valid_grouped = valid_data.groupby(xlabel)[ylabel].agg(['mean', 'std']).reset_index()
                
                # Plot with error bars
                plt.errorbar(train_grouped[xlabel], train_grouped['mean'], 
                           yerr=train_grouped['std'], label='Training', 
                           marker='o', capsize=3, capthick=1)
                plt.errorbar(valid_grouped[xlabel], valid_grouped['mean'], 
                           yerr=valid_grouped['std'], label='Validation', 
                           marker='s', capsize=3, capthick=1)
        
        plt.title(title, fontsize=14)
        plt.xlabel(xlabel, fontsize=12)
        plt.ylabel(ylabel, fontsize=12)
        if not seaborn_success:
            plt.legend(title='Data Type', fontsize=10)
        plt.grid(True, alpha=0.3)
        plt.ylim(0, 105)  # Set y-axis limits for accuracy (0-100)
        plt.tight_layout()
        
        if path:
            plt.savefig(os.path.join(path, f"{title.replace(' ', '_').lower()}.png"), dpi=300)

        if verbose:
            plt.show()
        else:
            plt.close()


    @staticmethod
    def load_training_history(model_id: str, exp: int = None, sub_exp: int = None):
        results_path = resolve_experiments_path(f"exp{exp}", f"exp{exp}-{sub_exp}", f"{model_id}", "results")
        num_simulations = len(os.listdir(results_path))

        all_sims_average_train_loss = []
        all_sims_average_valid_loss = []
        all_sims_average_train_accuracy = []
        all_sims_average_valid_accuracy = []

        for sim_num in range(num_simulations):
            sim_num += 1
            print(f"Processing Simulation {sim_num}/{num_simulations}")
            overall_results = load_jsonl(
                os.path.join(
                    results_path,
                    f"sim_{sim_num}",
                    f"all_simulation_{sim_num}.jsonl"
                )
            )

            sim_average_train_loss = []
            sim_average_valid_loss = []
            sim_average_train_accuracy = []
            sim_average_valid_accuracy = []

            for epoch in overall_results:
                sim_average_train_loss.append(epoch['average_train_loss'])
                sim_average_valid_loss.append(epoch['average_valid_loss'])
                sim_average_train_accuracy.append(epoch['average_train_accuracy'])
                sim_average_valid_accuracy.append(epoch['average_valid_accuracy'])

            all_sims_average_train_loss.append(sim_average_train_loss)
            all_sims_average_valid_loss.append(sim_average_valid_loss)
            all_sims_average_train_accuracy.append(sim_average_train_accuracy)
            all_sims_average_valid_accuracy.append(sim_average_valid_accuracy)

        return (
            all_sims_average_train_loss,
            all_sims_average_valid_loss,
            all_sims_average_train_accuracy,
            all_sims_average_valid_accuracy
        )        


    def format_training_results(self, model_id: str, save=True, save_path="", verbose=True):

        train_loss, valid_loss, train_accuracy, valid_accuracy = self.load_training_history(model_id, exp=self.exp, sub_exp=self.sub_exp)

        if save:
            path = save_path
        else:
            path = None

        ResultFormatter.plot_loss_over_epochs(
            train_loss,
            valid_loss,
            title=f"{model_id} - Training vs Validation Loss",
            fig_size=(9, 6),
            xlabel="Epoch",
            ylabel="Loss",
            path=path,
            verbose=verbose
        )

        ResultFormatter.plot_accuracy_over_epochs(
            train_accuracy,
            valid_accuracy,
            title=f"{model_id} - Training vs Validation Accuracy",
            fig_size=(9, 6),
            xlabel="Epoch",
            ylabel="Accuracy",
            path=path,
            verbose=verbose
        )

    
    ################################################################################
    # Format basic evaluation results
    ################################################################################

    @staticmethod
    def plot_predictions(
        predictions: List[List[int]],
        max_objects: int,
        fig_size=(8, 8),
        title='Predicted vs Actual Counts (with Weber Bounds)',
        xlabel='Actual Count',
        ylabel='Predicted Count',
        weber_fraction: float = 0.15,
        path: str = None,
        verbose: bool = False
    ) -> None:
        """Visualize predictions vs ground truth, with actual (ground truth) on X and predicted on Y."""
        pred_coords = np.array(predictions)

        plt.figure(figsize=fig_size)
        plt.scatter(pred_coords[:, 1], pred_coords[:, 0], alpha=0.5, label='Predictions')
        
        # Plot ideal prediction line (y = x)
        min_val = 0
        max_actual = int(np.ceil(pred_coords[:, 1].max()))
        max_pred = int(np.ceil(pred_coords[:, 0].max()))
        max_val = max(max_actual, max_pred, max_objects)
        plt.plot([min_val, max_val], [min_val, max_val], 'r--', label='Ideal prediction')
        
        # Weber bounds wrt actual values
        actual_counts = np.linspace(min_val, max_val, 300)
        upper_bound = actual_counts * (1 + weber_fraction)
        lower_bound = actual_counts * (1 - weber_fraction)
        plt.plot(actual_counts, upper_bound, 'g-.', label=f'Upper Weber Bound (+{weber_fraction})')
        plt.plot(actual_counts, lower_bound, 'b-.', label=f'Lower Weber Bound (-{weber_fraction})')
        plt.fill_between(actual_counts, lower_bound, upper_bound, color='gray', alpha=0.2, label='Weber Bound Range')

        plt.xlabel(xlabel)
        plt.ylabel(ylabel)
        plt.title(title, fontsize=14,
            # fontweight='bold'
        )
        plt.grid(True)
        plt.legend()
        plt.tight_layout()

        # Set x and y ticks to every integer from 0 to max_val (inclusive)
        plt.xticks(np.arange(0, max_val + 1))
        plt.yticks(np.arange(0, max_val + 1))
        plt.xlim(0, max_val)
        plt.ylim(0, max_val)
        
        if path:
            plt.savefig(os.path.join(path, 'prediction_scatter.png'), dpi=300)
            # plt.savefig(os.path.join(path, f"{title.replace(' ', '_').lower()}.png"), dpi=300)
        
        if verbose:
            plt.show()
        else:
            plt.close()


    @staticmethod
    def plot_boxplot_predictions(
        predictions: List[List[int]],
        fig_size=(14, 8),
        title='Distribution of Predictions per Actual Count',
        xlabel='Actual Count',
        ylabel='Predicted Count',
        weber_fraction: float = 0.15,
        path: str = None,
        verbose: bool = False
    ) -> None:
        """Visualize distribution of predictions per actual count using boxplots."""

        pred_coords = np.array(predictions)
        # pred_coords[:, 0]: Predicted, pred_coords[:, 1]: Actual

        # Group predictions by actual count
        predictions_by_actual: Dict[int, List[int]] = {}
        for pred, actual in pred_coords:
            predictions_by_actual.setdefault(actual, []).append(pred)

        # Sort and prepare for plotting
        sorted_actuals = sorted(predictions_by_actual)
        data = [predictions_by_actual[actual] for actual in sorted_actuals]

        plt.figure(figsize=fig_size)
        plt.boxplot(
            data,
            positions=sorted_actuals,
            widths=0.7,
            patch_artist=True,
            boxprops=dict(facecolor='lightblue', color='navy'),
            medianprops=dict(color='darkred')
        )

        # Overlay ideal (perfect prediction) line
        plt.plot(sorted_actuals, sorted_actuals, 'r--', label='Ideal prediction')

        if weber_fraction is not None:
            upper_bound = [(1 + weber_fraction) * x for x in sorted_actuals]
            lower_bound = [(1 - weber_fraction) * x for x in sorted_actuals]
            plt.plot(sorted_actuals, upper_bound, 'g-.', label=f'Upper Weber Bound (+{weber_fraction})')
            plt.plot(sorted_actuals, lower_bound, 'b-.', label=f'Lower Weber Bound (-{weber_fraction})')

        plt.xlabel(xlabel)
        plt.ylabel(ylabel)
        plt.title(title, fontsize=14,
            # fontweight='bold'
        )
        plt.legend()
        plt.grid(True, axis='y', linestyle=':')
        plt.tight_layout()
        # Set x and y ticks to every integer from min and max actual/predicted values (inclusive), and force x labels to int
        min_actual = int(np.floor(min(sorted_actuals)))
        max_actual = int(np.ceil(max(sorted_actuals)))
        min_pred = int(np.floor(min(pred_coords[:,0])))
        max_pred = int(np.ceil(max(pred_coords[:,0])))
        x_ticks = np.arange(min_actual, max_actual + 1)
        plt.xticks(x_ticks, [str(int(x)) for x in x_ticks])
        plt.yticks(np.arange(min_pred, max_pred + 1))
        
        if path:
            plt.savefig(os.path.join(path, 'prediction_scatter.png'), dpi=300)
        
        if verbose:
            plt.show()
        else:
            plt.close()


    @staticmethod
    def visualize_confusion_matrix(
        predictions: List[List[int]],
        fig_size=(10, 8),
        title='Confusion Matrix (Predicted vs Actual Counts)',
        xlabel='Ground Truth (Actual Count)',
        ylabel='Model Output (Predicted Count)',
        path: str = None,
        verbose: bool = False
    ) -> None:
        """
        Visualize model predictions against ground truth as a confusion matrix.
        
        Args:
            predictions: List of [prediction, ground_truth] pairs
        """
        
        # Convert to NumPy array for easier processing
        coords = np.array(predictions)
        
        # Determine grid size
        max_x, max_y = coords.max(axis=0)  # Get max x and y values for grid size
        
        # Create a grid initialized to zero
        grid = np.zeros((max_x + 1, max_y + 1))
        
        # Populate the grid with counts of each coordinate
        for x, y in coords:
            try:
                grid[x, y] += 1  # Increment the count at the coordinate
            except IndexError:
                print(f"Warning: Index out of bounds for coordinates: x={x}, y={y}")
        
        # Calculate percentages for each cell
        percentage_grid = grid.T
        
        for i, row in enumerate(grid.T):
            row_sum = row.sum()
            if row_sum > 0:  # Avoid division by zero
                for j, col in enumerate(row):
                    percentage_grid[i][j] = col / row_sum * 100
        
        percentage_grid = percentage_grid.T
        
        # Plot the heatmap with Seaborn
        plt.figure(figsize=fig_size)
        sns.heatmap(
            grid,
            cmap="YlOrRd",
            annot=percentage_grid,
            fmt=".1f",
            cbar_kws={'label': 'Count'},
            annot_kws={'size': 9}
        )
        plt.gca().invert_yaxis()
        plt.ylabel(ylabel)
        plt.xlabel(xlabel)
        plt.title(title, fontsize=14,
            # fontweight='bold'
        )
        plt.tight_layout()
        
        if path:
            plt.savefig(os.path.join(path, 'prediction_scatter.png'))
        
        if verbose:
            plt.show()
        else:
            plt.close()


    @staticmethod
    def load_evaluation_results(model_id: str, exp: int = None, sub_exp: int = None):
        results_path = resolve_experiments_path(f"exp{exp}", f"exp{exp}-{sub_exp}", f"{model_id}", "results")
        num_simulations = len(os.listdir(results_path))

        raw_predictions = []

        for sim_num in range(num_simulations):
            sim_num += 1
            print(f"Processing Simulation {sim_num}/{num_simulations}")
            overall_results = load_jsonl(
                os.path.join(
                    results_path,
                    f"sim_{sim_num}",
                    f"test_simulation_{sim_num}.jsonl"
                )
            )
            
            for step in overall_results:
                raw_predictions += step.get('predictions', [])

        rounded_predictions = [[round(item) for item in sublist] for sublist in raw_predictions]

        return raw_predictions, rounded_predictions
    
    
    def format_basic_evaluation_results(self, model_id: str, max_shapes: int, save=True, save_path="", verbose=True):

        raw_predictions, rounded_predictions = self.load_evaluation_results(model_id=model_id, exp=self.exp, sub_exp=self.sub_exp)

        if save:
            path = save_path
        else:
            path = None

        ResultFormatter.plot_predictions(
            predictions=raw_predictions,
            max_objects=max_shapes,
            fig_size=(6, 6),
            title=f"{model_id} - Raw Prediction vs Actual Counts",
            xlabel='Actual Count',
            ylabel='Predicted Count',
            path=None,
            verbose=verbose
        )

        ResultFormatter.plot_boxplot_predictions(
            predictions=raw_predictions,
            fig_size=(12, 6),
            title=f"{model_id} - Distribution of Predictions per Actual Count",
            xlabel='Actual Count',
            ylabel='Predicted Count',
            weber_fraction=None,
            path=path,
            verbose=verbose
        )

        ResultFormatter.visualize_confusion_matrix(
            predictions=rounded_predictions,
            fig_size=(7, 6),
            title=f"{model_id} - Confusion Matrix (Predicted vs Actual Counts)",
            xlabel='Ground Truth (Actual Count)',
            ylabel='Model Output (Predicted Count)',
            path=path,
            verbose=verbose
        )

    ################################################################################
    # Format comprehensive evaluation results
    ################################################################################

    @staticmethod
    def plot_error_analysis(
        predictions: List[List[int]],
        fig_size=(15, 10),
        title_prefix='Error Analysis',
        path: str = None,
        verbose: bool = False
    ) -> None:
        """Comprehensive error analysis with multiple subplots."""
        
        pred_coords = np.array(predictions)
        predicted = pred_coords[:, 0]
        actual = pred_coords[:, 1]
        
        # Calculate different types of errors
        absolute_error = np.abs(predicted - actual)
        relative_error = np.where(actual != 0, absolute_error / actual * 100, 0)
        signed_error = predicted - actual
        
        fig, axes = plt.subplots(2, 3, figsize=fig_size)
        fig.suptitle(f'{title_prefix} - Comprehensive Error Analysis', fontsize=16)
        
        # 1. Absolute Error Distribution
        axes[0, 0].hist(absolute_error, bins=20, alpha=0.7, color='blue', edgecolor='black')
        axes[0, 0].set_title('Absolute Error Distribution')
        axes[0, 0].set_xlabel('Absolute Error')
        axes[0, 0].set_ylabel('Frequency')
        axes[0, 0].axvline(np.mean(absolute_error), color='red', linestyle='--', 
                        label=f'Mean: {np.mean(absolute_error):.2f}')
        axes[0, 0].legend()
        
        # 2. Relative Error Distribution (only for actual > 0)
        valid_relative = relative_error[actual > 0]
        axes[0, 1].hist(valid_relative, bins=20, alpha=0.7, color='green', edgecolor='black')
        axes[0, 1].set_title('Relative Error Distribution (%)')
        axes[0, 1].set_xlabel('Relative Error (%)')
        axes[0, 1].set_ylabel('Frequency')
        axes[0, 1].axvline(np.mean(valid_relative), color='red', linestyle='--',
                        label=f'Mean: {np.mean(valid_relative):.1f}%')
        axes[0, 1].legend()
        
        # 3. Signed Error Distribution (bias analysis)
        axes[0, 2].hist(signed_error, bins=20, alpha=0.7, color='orange', edgecolor='black')
        axes[0, 2].set_title('Signed Error Distribution (Bias)')
        axes[0, 2].set_xlabel('Signed Error (Predicted - Actual)')
        axes[0, 2].set_ylabel('Frequency')
        axes[0, 2].axvline(0, color='black', linestyle='-', alpha=0.5)
        axes[0, 2].axvline(np.mean(signed_error), color='red', linestyle='--',
                        label=f'Mean Bias: {np.mean(signed_error):.2f}')
        axes[0, 2].legend()
        
        # 4. Error vs Actual Count
        axes[1, 0].scatter(actual, absolute_error, alpha=0.6, color='purple')
        axes[1, 0].set_title('Absolute Error vs Actual Count')
        axes[1, 0].set_xlabel('Actual Count')
        axes[1, 0].set_ylabel('Absolute Error')
        axes[1, 0].grid(True, alpha=0.3)
        
        # 5. Accuracy by Count (percentage correct for each count)
        unique_counts = np.unique(actual)
        accuracy_by_count = []
        for count in unique_counts:
            mask = actual == count
            correct = np.sum(np.abs(predicted[mask] - actual[mask]) < 0.5)  # Within 0.5 of true value
            accuracy = correct / np.sum(mask) * 100
            accuracy_by_count.append(accuracy)
        
        axes[1, 1].bar(unique_counts, accuracy_by_count, alpha=0.7, color='teal', edgecolor='black')
        axes[1, 1].set_title('Accuracy by Object Count')
        axes[1, 1].set_xlabel('Actual Count')
        axes[1, 1].set_ylabel('Accuracy (%)')
        axes[1, 1].set_ylim(0, 105)
        axes[1, 1].grid(True, alpha=0.3)
        
        # 6. Residuals vs Fitted (for regression diagnostics)
        axes[1, 2].scatter(predicted, signed_error, alpha=0.6, color='red')
        axes[1, 2].axhline(0, color='black', linestyle='-', alpha=0.5)
        axes[1, 2].set_title('Residuals vs Predicted Values')
        axes[1, 2].set_xlabel('Predicted Count')
        axes[1, 2].set_ylabel('Residual (Predicted - Actual)')
        axes[1, 2].xaxis.set_major_locator(plt.MultipleLocator(1))
        axes[1, 2].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if path:
            plt.savefig(os.path.join(path, f"{title_prefix.lower().replace(' ', '_')}_error_analysis.png"), dpi=300)
        
        if verbose:
            plt.show()
        else:
            plt.close()

    @staticmethod
    def calculate_performance_metrics(
        predictions: List[List[int]],
        title_prefix: str = 'Model Performance',
        verbose: bool = False
    ) -> Dict[str, float]:
        """Calculate comprehensive performance metrics."""
        
        pred_coords = np.array(predictions)
        predicted = pred_coords[:, 0]
        actual = pred_coords[:, 1]
        
        # Basic metrics
        mae = np.mean(np.abs(predicted - actual))
        mse = np.mean((predicted - actual) ** 2)
        rmse = np.sqrt(mse)
        
        # R-squared
        ss_res = np.sum((actual - predicted) ** 2)
        ss_tot = np.sum((actual - np.mean(actual)) ** 2)
        r2 = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0
        
        # Mean Absolute Percentage Error (MAPE) - only for non-zero actual values
        non_zero_mask = actual != 0
        mape = np.mean(np.abs((actual[non_zero_mask] - predicted[non_zero_mask]) / actual[non_zero_mask])) * 100 if np.any(non_zero_mask) else 0
        
        # Exact accuracy (predictions within 0.5 of actual)
        exact_accuracy = np.mean(np.abs(predicted - actual) < 0.5) * 100
        
        # Weber fraction compliance (within 15% for non-zero)
        weber_compliance = np.mean(np.abs(predicted[non_zero_mask] - actual[non_zero_mask]) <= 0.15 * actual[non_zero_mask]) * 100 if np.any(non_zero_mask) else 0
        
        metrics = {
            'MAE': mae,
            'MSE': mse,
            'RMSE': rmse,
            'R²': r2,
            'MAPE (%)': mape,
            'Exact Accuracy (%)': exact_accuracy,
            'Weber Compliance (%)': weber_compliance,
            'Mean Bias': np.mean(predicted - actual),
            'Std of Errors': np.std(predicted - actual)
        }
        
        if verbose:
            print(f"\n{title_prefix} Metrics:")
            print("=" * 40)
            for metric, value in metrics.items():
                print(f"{metric:<25}: {value:.3f}")
            
        return metrics

    @staticmethod
    def plot_weber_analysis(
        predictions: List[List[int]],
        weber_fractions: List[float] = [0.1, 0.15, 0.2, 0.25, 0.3],
        fig_size=(12, 8),
        title_prefix='Weber Law Analysis',
        path: str = None,
        verbose: bool = False
    ) -> None:
        """Analyze compliance with Weber's law at different fractions."""
        
        pred_coords = np.array(predictions)
        predicted = pred_coords[:, 0]
        actual = pred_coords[:, 1]
        
        # Filter out zero actual values for Weber analysis
        non_zero_mask = actual > 0
        pred_nz = predicted[non_zero_mask]
        actual_nz = actual[non_zero_mask]
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=fig_size)
        fig.suptitle(f'{title_prefix} - Weber Law Compliance', fontsize=14)
        
        # Plot 1: Compliance rate vs Weber fraction
        compliance_rates = []
        for fraction in weber_fractions:
            within_bounds = np.abs(pred_nz - actual_nz) <= fraction * actual_nz
            compliance_rate = np.mean(within_bounds) * 100
            compliance_rates.append(compliance_rate)
        
        ax1.plot(weber_fractions, compliance_rates, 'bo-', linewidth=2, markersize=8)
        ax1.set_xlabel('Weber Fraction')
        ax1.set_ylabel('Compliance Rate (%)')
        ax1.set_title('Weber Law Compliance vs Fraction')
        ax1.grid(True, alpha=0.3)
        ax1.set_ylim(0, 105)
        
        # Plot 2: Relative error vs actual count
        relative_errors = np.abs(pred_nz - actual_nz) / actual_nz
        ax2.scatter(actual_nz, relative_errors, alpha=0.6, color='green')
        
        # Add Weber bound lines
        for fraction in [0.15, 0.2]:
            ax2.axhline(fraction, color='red', linestyle='--', alpha=0.7, 
                    label=f'Weber {fraction:.0%}')
        
        ax2.set_xlabel('Actual Count')
        ax2.set_ylabel('Relative Error')
        ax2.set_title('Relative Error vs Actual Count')
        ax2.xaxis.set_major_locator(plt.MultipleLocator(1))
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if path:
            plt.savefig(os.path.join(path, f"{title_prefix.lower().replace(' ', '_')}_weber_analysis.png"), dpi=300)
        
        if verbose:
            plt.show()
        else:
            plt.close()

    @staticmethod
    def plot_prediction_reliability(
        predictions: List[List[int]],
        fig_size=(12, 5),
        title_prefix='Prediction Reliability',
        path: str = None,
        verbose: bool = False
    ) -> None:
        """Analyze prediction reliability and calibration."""
        
        pred_coords = np.array(predictions)
        predicted = pred_coords[:, 0]
        actual = pred_coords[:, 1]
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=fig_size)
        fig.suptitle(f'{title_prefix} - Reliability Analysis', fontsize=14)
        
        # Plot 1: Prediction intervals (show spread of predictions for each actual count)
        unique_actuals = np.unique(actual)
        means = []
        stds = []
        
        for count in unique_actuals:
            mask = actual == count
            pred_for_count = predicted[mask]
            means.append(np.mean(pred_for_count))
            stds.append(np.std(pred_for_count))
        
        ax1.errorbar(unique_actuals, means, yerr=stds, fmt='bo-', capsize=5, capthick=2)
        ax1.plot(unique_actuals, unique_actuals, 'r--', label='Perfect prediction')
        ax1.set_xlabel('Actual Count')
        ax1.set_ylabel('Mean Predicted Count ± Std')
        ax1.set_title('Prediction Means with Error Bars')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Plot 2: Calibration plot (binned accuracy)
        # Bin predictions and show actual vs predicted probability
        bin_edges = np.linspace(0, max(np.max(predicted), np.max(actual)), 11)
        bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
        
        binned_actual = []
        binned_predicted = []
        
        for i in range(len(bin_edges) - 1):
            mask = (predicted >= bin_edges[i]) & (predicted < bin_edges[i + 1])
            if np.any(mask):
                binned_actual.append(np.mean(actual[mask]))
                binned_predicted.append(np.mean(predicted[mask]))
        
        ax2.scatter(binned_predicted, binned_actual, s=100, alpha=0.7, color='purple')
        ax2.plot([0, max(bin_centers)], [0, max(bin_centers)], 'r--', label='Perfect calibration')
        ax2.set_xlabel('Mean Predicted Count (binned)')
        ax2.set_ylabel('Mean Actual Count')
        ax2.set_title('Calibration Plot')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if path:
            plt.savefig(os.path.join(path, f"{title_prefix.lower().replace(' ', '_')}_reliability.png"), dpi=300)
        
        if verbose:
            plt.show()
        else:
            plt.close()

    @staticmethod
    def create_summary_report(
        model_id: str,
        predictions: List[List[int]],
        data_config,
        metrics: Dict[str, float] = None,
        path: str = None,
        verbose: bool = True
    ) -> None:
        """Create a comprehensive summary report."""
        
        pred_coords = np.array(predictions)
        predicted = pred_coords[:, 0]
        actual = pred_coords[:, 1]
        
        # Create the report content
        report_lines = []
        report_lines.append("="*80)
        report_lines.append(f"COMPREHENSIVE ANALYSIS REPORT - {model_id}")
        report_lines.append("="*80)
        report_lines.append(f"Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        report_lines.append("")
        
        report_lines.append("Dataset Information:")
        report_lines.append(f"- Total predictions: {len(predictions)}")
        report_lines.append(f"- Actual count range: {int(actual.min())} to {int(actual.max())}")
        report_lines.append(f"- Predicted count range: {predicted.min():.2f} to {predicted.max():.2f}")
        report_lines.append(f"- Max objects in config: {data_config.test_set_config.max_shapes}")
        report_lines.append("")
        
        # Performance metrics
        if metrics:
            report_lines.append("Performance Metrics:")
            for metric, value in metrics.items():
                report_lines.append(f"- {metric}: {value:.3f}")
            report_lines.append("")
        
        report_lines.append("Error Analysis:")
        absolute_errors = np.abs(predicted - actual)
        report_lines.append(f"- Min absolute error: {absolute_errors.min():.3f}")
        report_lines.append(f"- Max absolute error: {absolute_errors.max():.3f}")
        report_lines.append(f"- 95th percentile error: {np.percentile(absolute_errors, 95):.3f}")
        report_lines.append("")
        
        # Count-specific analysis
        report_lines.append("Count-specific Performance:")
        unique_counts = np.unique(actual)
        for count in unique_counts:
            mask = actual == count
            count_predictions = predicted[mask]
            count_mae = np.mean(np.abs(count_predictions - count))
            count_accuracy = np.mean(np.abs(count_predictions - count) < 0.5) * 100
            report_lines.append(f"- Count {int(count)}: MAE={count_mae:.3f}, Exact Accuracy={count_accuracy:.1f}% (n={np.sum(mask)})")
        
        # Print to console if verbose
        if verbose:
            for line in report_lines:
                print(line)
        
        # Save to file if path is provided
        if path:
            report_filename = f"{model_id}_summary_report.txt"
            report_filepath = os.path.join(path, report_filename)
            
            try:
                with open(report_filepath, 'w', encoding='utf-8') as f:
                    for line in report_lines:
                        f.write(line + '\n')
                
                if verbose:
                    print(f"\nSummary report saved to: {report_filepath}")
                    
            except Exception as e:
                print(f"Error saving summary report: {e}")

    def format_comprehensive_evaluation_results(self, model_id: str, data_config, save=True, save_path="", verbose=True):

        raw_predictions, _ = self.load_evaluation_results(model_id=model_id, exp=self.exp, sub_exp=self.sub_exp)

        if save:
            path = save_path
        else:
            path = None

        # Error analysis
        ResultFormatter.plot_error_analysis(
            predictions=raw_predictions,
            fig_size=(18, 12),
            title_prefix=f"{model_id}",
            path=path,
            verbose=verbose
        )

        # Weber law analysis
        ResultFormatter.plot_weber_analysis(
            predictions=raw_predictions,
            fig_size=(9, 6),
            title_prefix=f"{model_id}",
            path=path,
            verbose=verbose
        )

        # Reliability analysis
        ResultFormatter.plot_prediction_reliability(
            predictions=raw_predictions,
            fig_size=(12, 6),
            title_prefix=f"{model_id}",
            path=path,
            verbose=verbose
        )

        # Performance metrics
        metrics = ResultFormatter.calculate_performance_metrics(
            predictions=raw_predictions,
            title_prefix=f"{model_id}",
            verbose=False
        )

        # Generate summary report
        ResultFormatter.create_summary_report(
            model_id=model_id,
            predictions=raw_predictions,
            data_config=data_config,
            metrics=metrics,
            path=path,
            verbose=verbose
        )