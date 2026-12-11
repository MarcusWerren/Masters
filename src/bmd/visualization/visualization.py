import os
import numpy as np
import matplotlib.pyplot as plt
from typing import List, Dict, Tuple

##############################################################
# MARK: Visualization functions
##############################################################
def visualize_binary_heatmap(matrices, cmap='binary', fig_size=None, titles=None, ncols=None, verbose=True) -> None:
    """
    Visualize binary heatmaps for one or multiple matrices.
    
    Args:
        matrices: Single 2D matrix or list of 2D matrices to visualize
        cmap: Colormap to use (default: 'binary')
        fig_size: Figure size tuple. If None, automatically calculated based on number of matrices
        titles: Single title string or list of titles for each matrix. If None, uses default titles
        ncols: Number of columns for subplot layout. If None, uses square-ish layout
        verbose: Whether to display the plot. If False, plot is saved but not shown
    """
    # Handle single matrix input
    if isinstance(matrices, (list, tuple)):
        matrix_list = [np.array(matrix) for matrix in matrices]
    else:
        matrix_list = [np.array(matrices)]
    
    # Validate that all inputs are 2D matrices
    for i, binary_matrix in enumerate(matrix_list):
        if binary_matrix.ndim != 2:
            raise ValueError(f"Matrix {i} must be a 2D binary matrix.")
    
    num_matrices = len(matrix_list)
    
    # Handle titles
    if titles is None:
        if num_matrices == 1:
            titles = ["Binary Heatmap"]
        else:
            titles = [f"Binary Heatmap {i+1}" for i in range(num_matrices)]
    elif isinstance(titles, str):
        titles = [titles]
    elif len(titles) != num_matrices:
        raise ValueError(f"Number of titles ({len(titles)}) must match number of matrices ({num_matrices})")
    
    # Calculate subplot layout
    if ncols is None:
        ncols = min(num_matrices, int(np.ceil(np.sqrt(num_matrices))))
    nrows = int(np.ceil(num_matrices / ncols))
    
    # Calculate figure size if not provided
    if fig_size is None:
        base_size = 6
        fig_size = (base_size * ncols, base_size * nrows)
    
    # Create the figure and subplots
    fig, axes = plt.subplots(nrows, ncols, figsize=fig_size)
    
    # Handle single subplot case
    if num_matrices == 1:
        axes = [axes]
    elif nrows == 1:
        axes = axes.flatten() if ncols > 1 else [axes]
    else:
        axes = axes.flatten()
    
    # Plot each matrix
    for i, (binary_matrix, title) in enumerate(zip(matrix_list, titles)):
        ax = axes[i]
        rows, cols = binary_matrix.shape
        
        # Create the heatmap visualization
        im = ax.imshow(binary_matrix, cmap=cmap, interpolation='nearest')
        ax.grid(visible=True, color='gray', linestyle='--', linewidth=0.5)
        ax.set_xticks(np.arange(0, cols))
        ax.set_xticklabels(np.arange(1, cols + 1))
        ax.set_yticks(np.arange(0, rows))
        ax.set_yticklabels(np.arange(1, rows + 1))
        ax.set_title(title, fontsize=14)
        
        # Add colorbar for each subplot
        plt.colorbar(im, ax=ax, label="Value")
    
    # Hide unused subplots
    for i in range(num_matrices, len(axes)):
        axes[i].set_visible(False)
    
    plt.tight_layout()
    if verbose:
        plt.show()
    else:
        plt.close()


def plot_history(history: Dict[str, List[float]], path: str = None, verbose: bool = False) -> None:
    """Plot training history."""
    # Validate history data
    required_keys = ['train_loss', 'val_loss', 'train_accuracy', 'val_accuracy']
    for key in required_keys:
        if key not in history or len(history[key]) == 0:
            raise ValueError(f"History must contain non-empty '{key}' data")
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    
    # Plot loss
    ax1.plot(history['train_loss'], label='Train Loss')
    ax1.plot(history['val_loss'], label='Validation Loss')
    ax1.set_xlabel('Batch')
    ax1.set_ylabel('Loss')
    ax1.set_yscale('log')  # Set y-axis to logarithmic scale
    ax1.legend()
    ax1.set_title('Loss Curve')
    
    # Plot accuracy
    ax2.plot(history['train_accuracy'], label='Train Accuracy')
    ax2.plot(history['val_accuracy'], label='Validation Accuracy')
    ax2.set_xlabel('Batch')
    ax2.set_ylabel('Accuracy (%)')
    ax2.set_yscale('linear')  # Set y-axis to linear scale
    ax2.set_ylim(0, 100)  # Set y-axis range to 0-100
    ax2.legend()
    ax2.set_title('Accuracy Curve')
    
    plt.tight_layout()
    if path:
        plt.savefig(os.path.join(path, 'training_history.png') if path else 'training_history.png')
        print(f'Saved training history plot to {os.path.join(path, "training_history.png")}')
    else:
        print('Did not save training history plot, no path provided.')

    if verbose:
        plt.show()
    else:
        plt.close()
    

def plot_predictions(
    predictions: List[List[int]],
    max_objects: int,
    path: str = None,
    weber_fraction: float = 0.15,
    verbose: bool = False
) -> None:
    """Visualize predictions vs ground truth, with actual (ground truth) on X and predicted on Y."""
    pred_coords = np.array(predictions)

    plt.figure(figsize=(8, 8))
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

    plt.xlabel('Actual Count')
    plt.ylabel('Predicted Count')
    plt.title('Predicted vs Actual Counts (with Weber Bounds)')
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    # Set x and y ticks to every integer from 0 to max_val (inclusive)
    plt.xticks(np.arange(0, max_val + 1))
    plt.yticks(np.arange(0, max_val + 1))
    plt.xlim(0, max_val)
    plt.ylim(0, max_val)
    
    if path:
        plt.savefig(os.path.join(path, 'prediction_scatter.png'))
        print(f'Saved plot to {os.path.join(path, "prediction_scatter.png")}')
    else:
        print('Did not save plot, no path provided.')
    
    if verbose:
        plt.show()
    else:
        plt.close()


def plot_boxplot_predictions(
    predictions: List[List[int]],
    path: str = "",
    weber_fraction: float = None,  # Optional: for overlay lines,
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

    plt.figure(figsize=(14, 8))
    plt.boxplot(data, positions=sorted_actuals, widths=0.7, patch_artist=True,
                boxprops=dict(facecolor='lightblue', color='navy'),
                medianprops=dict(color='darkred'))

    # Overlay ideal (perfect prediction) line
    plt.plot(sorted_actuals, sorted_actuals, 'r--', label='Ideal prediction')

    if weber_fraction is not None:
        upper_bound = [(1 + weber_fraction) * x for x in sorted_actuals]
        lower_bound = [(1 - weber_fraction) * x for x in sorted_actuals]
        plt.plot(sorted_actuals, upper_bound, 'g-.', label=f'Upper Weber Bound (+{weber_fraction})')
        plt.plot(sorted_actuals, lower_bound, 'b-.', label=f'Lower Weber Bound (-{weber_fraction})')

    plt.xlabel('Actual Count')
    plt.ylabel('Predicted Count')
    plt.title('Boxplot of Predicted Counts Per Actual Count')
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
        plt.savefig(os.path.join(path, 'box_plot.png'))
        print(f'Saved plot to {os.path.join(path, "box_plot.png")}')
    else:
        print('Did not save plot, no path provided.')
    
    if verbose:
        plt.show()
    else:
        plt.close()



def visualize_confusion_matrix(
    predictions: List[List[int]],
    path: str = "",
    show_numbers: bool = True,
    verbose: bool = False
) -> None:
    """
    Visualize model predictions against ground truth as a confusion matrix.
    
    Args:
        predictions: List of [prediction, ground_truth] pairs
    """
    import seaborn as sns
    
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
    plt.figure(figsize=(10, 8))

    if show_numbers:
        sns.heatmap(
            grid,
            cmap="YlOrRd",
            annot=percentage_grid,
            fmt=".1f",
            cbar_kws={'label': 'Count'},
            annot_kws={'size': 9}
        )
    else:
        sns.heatmap(
            grid,
            cmap="YlOrRd",
            cbar_kws={'label': 'Count'},
            annot=False
        )
    plt.gca().invert_yaxis()
    plt.ylabel("Model Output (Predicted Count)")
    plt.xlabel("Ground Truth (Actual Count)")
    plt.title("Confusion Matrix (Predicted vs. Actual Counts)")
    plt.tight_layout()
    
    if path:
        plt.savefig(os.path.join(path, 'confusion_matrix.png'))
        print(f'Saved confusion matrix plot to {os.path.join(path, "confusion_matrix.png")}')
    else:
        print('Did not save confusion matrix plot, no path provided.')
    
    if verbose:
        plt.show()
    else:
        plt.close()