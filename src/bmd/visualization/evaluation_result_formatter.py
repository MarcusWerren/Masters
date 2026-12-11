from ..utils.utils import resolve_experiments_path
from ..utils.io import load_jsonl
from .plot_utils import PlotUtils

import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from datetime import datetime
import os
import json
from scipy import stats
from typing import List, Dict, Optional, Any, Tuple, Literal
from itertools import combinations



class EvaluationResultFormatter:
    def __init__(self, exp: int, sub_exp: int, model_id: str, save_path: str = None):
        self.exp = exp
        self.sub_exp = sub_exp
        self.model_id = model_id
        self.save_path = save_path

    ################################################################################
    # Format basic evaluation results
    ################################################################################
    def plot_predictions(
        self,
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
        
        colors = PlotUtils._configure_plot_style()

        pred_coords = np.array(predictions)

        fig, ax = plt.subplots(figsize=fig_size)
        
        # Plot predictions with professional styling
        ax.scatter(pred_coords[:, 1], pred_coords[:, 0], alpha=0.3, s=30,
                  color=colors['tenth'], edgecolors='white', linewidth=0.5,
                  label='Predictions')
        
        # Plot ideal prediction line
        min_val = 0
        max_actual = int(np.ceil(pred_coords[:, 1].max()))
        max_pred = int(np.ceil(pred_coords[:, 0].max()))
        max_val = max(max_actual, max_pred, max_objects)
        ax.plot(
            [min_val, max_val],
            [min_val, max_val],
            color=colors['fourth'],
            linestyle='--',
            linewidth=2.5,
            label='Ideal prediction',
            alpha=0.9
        )
        # Weber bounds wrt actual values
        actual_counts = np.linspace(min_val, max_val, 300)
        upper_bound = actual_counts * (1 + weber_fraction)
        lower_bound = actual_counts * (1 - weber_fraction)
        ax.plot(
            actual_counts,
            upper_bound,
            color=colors['ninth'],
            linestyle='-.',
            linewidth=2,
            alpha=0.8,
            # label=f'Upper Weber Bound (+{weber_fraction})'
        )
        ax.plot(
            actual_counts,
            lower_bound,
            color=colors['ninth'],
            linestyle='-.',
            linewidth=2,
            alpha=0.8,
            # label=f'Lower Weber Bound (-{weber_fraction})'
            )
        ax.fill_between(
            actual_counts,
            lower_bound,
            upper_bound,
            color='gray',
            alpha=0.15,
            label=f'Weber Bound Range ({weber_fraction})'
        )

        # Apply professional enhancements
        PlotUtils._add_plot_enhancements(
            ax,
            title=PlotUtils.map_model_id(self.model_id),
            xlabel=xlabel,
            ylabel=ylabel,
            colors=colors
        )            

        # Professional legend
        legend = ax.legend(
            loc='upper left',
            frameon=True,
            fancybox=False,
            shadow=False,
            framealpha=0.95,
            edgecolor=colors['text']
        )
        legend.get_frame().set_facecolor('white')

        # Set x and y ticks to every integer from 0 to max_val (inclusive)
        if max_val > 20:
            step = 5
        else:
            step = 1

        ax.set_xticks(np.arange(0, max_val + 1, step))
        ax.set_yticks(np.arange(0, max_val + 1, step))
        ax.set_xlim(0, max_val)
        ax.set_ylim(0, max_val)
    
        
        plt.tight_layout()
        
        if path:
            filename = PlotUtils.format_save_path(
                path=path,
                model_id=self.model_id,
                plot_directory="evaluation_result/raw_predictions",
                plot_name="raw_predictions",
                exp=self.exp,
                sub_exp=self.sub_exp
            )

            plt.savefig(filename, dpi=300, bbox_inches='tight', facecolor='white', edgecolor='none')

        if verbose:
            plt.show()
        else:
            plt.close()

    def plot_boxplot_predictions(
        self,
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
        # Configure professional styling with orange and blue palette
        colors = PlotUtils._configure_plot_style()

        pred_coords = np.array(predictions)

        # Group predictions by actual count
        predictions_by_actual: Dict[int, List[int]] = {}
        for pred, actual in pred_coords:
            predictions_by_actual.setdefault(actual, []).append(pred)

        # Sort and prepare for plotting
        sorted_actuals = sorted(predictions_by_actual)
        data = [predictions_by_actual[actual] for actual in sorted_actuals]

        fig, ax = plt.subplots(figsize=fig_size)
        
        # Professional boxplot styling with orange and blue
        box_plot = ax.boxplot(
            data,
            positions=sorted_actuals,
            widths=0.6,  
            patch_artist=True,
            boxprops=dict(facecolor=colors['ninth'], color=colors['text'], alpha=0.6, linewidth=1.5),
            medianprops=dict(color=colors['eighth'], linewidth=2.0),
            whiskerprops=dict(color=colors['text'], linewidth=1.5),
            capprops=dict(color=colors['text'], linewidth=1.5),
            flierprops=dict(
                marker='o', 
                markerfacecolor=colors['eighth'], 
                # markeredgecolor=colors['text'], 
                markeredgecolor=colors['sixth'], 
                markersize=5, alpha=0.5)
        )

        # Overlay ideal (perfect prediction) line
        ax.plot(sorted_actuals, sorted_actuals, color=colors['main'], linestyle='--', linewidth=2.5, alpha=0.9, label='Ideal prediction')

        if weber_fraction is not None:
            upper_bound = [(1 + weber_fraction) * x for x in sorted_actuals]
            lower_bound = [(1 - weber_fraction) * x for x in sorted_actuals]
            ax.plot(sorted_actuals, upper_bound, color=colors['third'], linestyle='-.', linewidth=2, alpha=0.8, label=f'Upper Weber Bound (+{weber_fraction})')
            ax.plot(sorted_actuals, lower_bound, color=colors['third'], linestyle='-.', linewidth=2, alpha=0.8, label=f'Lower Weber Bound (-{weber_fraction})')

        # Apply professional enhancements
        PlotUtils._add_plot_enhancements(
            ax,
            title=PlotUtils.map_model_id(self.model_id),
            xlabel=xlabel,
            ylabel=ylabel,
            colors=colors
        )
        
        # Professional legend
        legend = ax.legend(loc='upper left', frameon=True, fancybox=False, 
                          shadow=False, framealpha=0.95, edgecolor=colors['text'])
        legend.get_frame().set_facecolor('white')
        
        # Set x and y ticks to every integer and force x labels to int
        min_actual = int(np.floor(min(sorted_actuals)))
        max_actual = int(np.ceil(max(sorted_actuals)))
        min_pred = int(np.floor(min(pred_coords[:,0])))
        max_pred = int(np.ceil(max(pred_coords[:,0])))

        if max_actual > 20:
            step = 5
        else:
            step = 1
            
        x_ticks = np.arange(min_actual, max_actual + 1, step)
        ax.set_xticks(x_ticks)
        ax.set_xticklabels([str(int(x)) for x in x_ticks])
        ax.set_yticks(np.arange(min_pred, max_pred + 1, step))

        plt.tight_layout()
        
        if path:
            filename = PlotUtils.format_save_path(
                path=path,
                model_id=self.model_id,
                plot_directory="evaluation_result/box_plot_raw_predictions",
                plot_name="box_plot_raw_predictions",
                exp=self.exp,
                sub_exp=self.sub_exp
            )

            plt.savefig(filename, dpi=300, bbox_inches='tight', facecolor='white', edgecolor='none')
        
        if verbose:
            plt.show()
        else:
            plt.close()

    def visualize_confusion_matrix(
        self,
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
        # Configure professional styling
        colors = PlotUtils._configure_plot_style()
        
        # Convert to NumPy array for easier processing
        coords = np.array(predictions)
        
        # Determine grid size
        max_x, max_y = coords.max(axis=0)
        
        # Create a grid initialized to zero
        grid = np.zeros((max_x + 1, max_y + 1))
        
        # Populate the grid with counts
        for x, y in coords:
            try:
                grid[x, y] += 1
            except IndexError:
                print(f"Warning: Index out of bounds for coordinates: x={x}, y={y}")
        
        # Calculate percentages for annotation
        percentage_grid = grid.T
        for i, row in enumerate(grid.T):
            row_sum = row.sum()
            if row_sum > 0:
                for j, col in enumerate(row):
                    percentage_grid[i][j] = col / row_sum * 100
        percentage_grid = percentage_grid.T
        
        # Create professional heatmap
        fig, ax = plt.subplots(figsize=fig_size)
        
        # Use professional colormap
        im = sns.heatmap(
            grid,
            cmap="YlOrRd",
            annot=percentage_grid,
            fmt=".1f",
            cbar_kws={'label': 'Count', 'shrink': 0.7},
            annot_kws={'size': 10},
            linewidths=0.0,
            linecolor='gray',
            ax=ax,
            square=True,
            vmin=0,
            vmax=100,
        )
        
        # Invert y-axis for correct orientation
        ax.invert_yaxis()
        
        # Apply professional enhancements
        PlotUtils._add_plot_enhancements(
            ax,
            title=PlotUtils.map_model_id(self.model_id),
            xlabel=xlabel,
            ylabel=ylabel,
            colors=colors
        )

        # Professional colorbar styling
        cbar = ax.collections[0].colorbar
        cbar.ax.tick_params(labelsize=11, colors=colors['text'])
        cbar.set_label('', fontsize=0, color=colors['text'])
        
        plt.tight_layout()
        
        if path:
            filename = PlotUtils.format_save_path(
                path=path,
                model_id=self.model_id,
                plot_directory="evaluation_result/prediction_confusion_matrix",
                plot_name="prediction_confusion_matrix",
                exp=self.exp,
                sub_exp=self.sub_exp
            )

            plt.savefig(filename, dpi=300, bbox_inches='tight', facecolor='white', edgecolor='none')
        
        if verbose:
            plt.show()
        else:
            plt.close()

    def load_evaluation_results(self):
        """
        Load predictions and compute per-simulation accuracy.

        Returns:
            raw_predictions: list of [x, y] across all simulations
            rounded_predictions: list of [round(x), round(y)] across all simulations
            simulation_accuracies: list[float] accuracy for each simulation (in sim_1..sim_N order)
        """
        results_path = resolve_experiments_path(f"exp{self.exp}", f"exp{self.exp}-{self.sub_exp}", f"{self.model_id}", "results")

        # Only consider directories named sim_*
        sim_dirs = sorted(
            [d for d in os.listdir(results_path) if d.startswith("sim_")],
            key=lambda d: int(d.split("_")[1])
        )

        raw_predictions = []
        simulation_accuracies = []

        for idx, sim_dir in enumerate(sim_dirs, start=1):
            sim_num = int(sim_dir.split("_")[1])
            # print(f"Processing Simulation {idx}/{len(sim_dirs)} (sim_{sim_num})")
            overall_results = load_jsonl(
                os.path.join(
                    results_path,
                    sim_dir,
                    f"test_simulation_{sim_num}.jsonl"
                )
            )

            sim_raw = []
            correct = 0
            total = 0

            for step in overall_results:
                preds = step.get("predictions", [])
                if not preds:
                    continue
                sim_raw.extend(preds)
                for x, y in preds:
                    if round(x) == round(y):
                        correct += 1
                    total += 1

            # Append per-simulation accuracy
            simulation_accuracies.append((correct / total) if total else float("nan"))
            # Accumulate raw predictions across all sims
            raw_predictions.extend(sim_raw)

        rounded_predictions = [[round(x), round(y)] for x, y in raw_predictions]

        return raw_predictions, rounded_predictions, simulation_accuracies
    
    def format_basic_evaluation_results(self, max_shapes: int, save=True, verbose=True):

        raw_predictions, rounded_predictions, _ = self.load_evaluation_results()

        if save:
            path = self.save_path
        else:
            path = None

        self.plot_predictions(
            predictions=raw_predictions,
            max_objects=max_shapes,
            fig_size=(6, 6),
            title=f"{PlotUtils.map_model_id(self.model_id)}:\nModel Output (Raw Prediction) vs Ground Truth",
            xlabel='Ground Truth',
            ylabel='Model Output (Raw Prediction)',
            path=path,
            verbose=verbose
        )

        self.plot_boxplot_predictions(
            predictions=raw_predictions,
            fig_size=(6, 6),
            title=f"{PlotUtils.map_model_id(self.model_id)}:\nDistribution of Predictions per Ground Truth",
            xlabel='Ground Truth',
            ylabel='Model Output (Raw Prediction)',
            weber_fraction=None,
            path=path,
            verbose=verbose
        )

        self.visualize_confusion_matrix(
            predictions=rounded_predictions,
            fig_size=(6.5, 6.5),
            title=f"{PlotUtils.map_model_id(self.model_id)}:\nConfusion Matrix (Predicted vs Ground Truth)",
            xlabel='Ground Truth',
            ylabel='Model Output (Binned Prediction)',
            path=path,
            verbose=verbose
        )
    
    ################################################################################
    # Format comprehensive evaluation results
    ################################################################################
    def plot_error_analysis(
        self,
        predictions: List[List[int]],
        fig_size=(8, 6),
        title_prefix='Error Analysis',
        path: str = None,
        verbose: bool = False,
        dense_count_threshold: int = 20,
        dense_error_bars: Literal['band', 'none'] = 'band'
    ) -> None:
        """Comprehensive error analysis with individual plots.

        The accuracy-by-count panel switches to a decluttered layout once the
        number of distinct counts exceeds `dense_count_threshold`. At 8 counts
        the per-bar error bars and percentage labels are readable; at 80 they
        collapse into noise. In dense mode the percentage labels are dropped,
        the x-axis is thinned to roughly sixteen ticks, and the 95% confidence
        intervals are drawn as a shaded band (`dense_error_bars='band'`) or
        omitted entirely (`'none'`).
        """
        
        colors = PlotUtils._configure_plot_style()

        pred_coords = np.array(predictions)
        predicted = pred_coords[:, 0]
        actual = pred_coords[:, 1]
        
        # Calculate different types of errors
        absolute_error = np.abs(predicted - actual)
        relative_error = np.where(actual != 0, absolute_error / actual * 100, 0)
        signed_error = predicted - actual
        
        # 1. Absolute Error Distribution
        fig, ax = plt.subplots(figsize=fig_size)
        ax.hist(absolute_error, bins=20, alpha=0.7, color=colors['third'], edgecolor='black')
        PlotUtils._add_plot_enhancements(
            ax,
            # title=f'{title_prefix}:\nAbsolute Error Distribution',
            title=PlotUtils.map_model_id(self.model_id),
            xlabel='Absolute Error',
            ylabel='Frequency',
            colors=colors
        )
        ax.axvline(np.mean(absolute_error), color=colors['accent'], linestyle='--', label=f'Mean: {np.mean(absolute_error):.2f}')
        ax.legend()
        
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        if path:
            filename = PlotUtils.format_save_path(
                path=path,
                model_id=self.model_id,
                plot_directory="evaluation_result/absolute_error_distribution",
                plot_name="absolute_error_distribution",
                exp=self.exp,
                sub_exp=self.sub_exp
            )
            plt.savefig(filename, dpi=300, bbox_inches='tight', facecolor='white', edgecolor='none')

        if verbose:
            plt.show()
        else:
            plt.close()
        
        # 2. Signed Error Distribution (bias analysis)
        fig, ax = plt.subplots(figsize=fig_size)

        _mean_bias = float(np.mean(signed_error))
        _std_bias = float(np.std(signed_error))
        _bins = np.linspace(signed_error.min(), signed_error.max(), 30)

        # Split positive/negative bars for immediate visual bias read-out
        neg_vals = signed_error[signed_error <= 0]
        pos_vals = signed_error[signed_error > 0]
        ax.hist(neg_vals, bins=_bins, color=colors['main'], alpha=0.75,
                edgecolor='white', linewidth=0.4, label='Under-prediction')
        ax.hist(pos_vals, bins=_bins, color=colors['second'], alpha=0.75,
                edgecolor='white', linewidth=0.4, label='Over-prediction')

        # KDE overlay – pure NumPy to avoid LAPACK/Accelerate crash on macOS ARM
        def _numpy_kde(values, x_grid, bw_scale=1.06):
            vals = np.asarray(values, dtype=float).ravel()
            n = len(vals)
            std = vals.std(ddof=1) or 1.0
            bw = bw_scale * std * n ** (-0.2)
            diff = (np.asarray(x_grid)[:, None] - vals[None, :]) / bw
            return np.exp(-0.5 * diff ** 2).mean(axis=1) / (bw * np.sqrt(2.0 * np.pi))

        _kde_x = np.linspace(signed_error.min(), signed_error.max(), 300)
        _kde_y = _numpy_kde(signed_error, _kde_x)
        ax2 = ax.twinx()
        ax2.plot(_kde_x, _kde_y, color=colors['text'], linewidth=1.8, alpha=0.7, linestyle='-')
        ax2.set_yticks([])
        ax2.set_ylabel('')

        # Reference lines
        ax.axvline(0, color=colors['text'], linestyle='-', linewidth=1.2, alpha=0.6, label='Zero bias')
        ax.axvline(_mean_bias, color=colors['accent'], linestyle='--', linewidth=1.5,
                   label=f'Mean: {_mean_bias:+.2f}')
        ax.axvspan(_mean_bias - _std_bias, _mean_bias + _std_bias,
                   color=colors['accent'], alpha=0.07, label=f'±1σ ({_std_bias:.2f})')

        # Left legend: bar categories + reference lines (must be added as artist
        # before creating the second legend, otherwise it gets replaced)
        from matplotlib.lines import Line2D
        left_legend = ax.legend(loc='upper left', fontsize=10, framealpha=0.85)
        ax.add_artist(left_legend)

        # Right legend: stats summary (no marker, text only)
        stats_handles = [
            Line2D([0], [0], color='none',
                   label=f'Mean: {_mean_bias:+.3f}'),
            Line2D([0], [0], color='none',
                   label=f'Std:   {_std_bias:.3f}'),
        ]
        ax.legend(handles=stats_handles, loc='upper right',
                  fontsize=10, framealpha=0.85,
                  handlelength=0, handletextpad=0)
        PlotUtils._add_plot_enhancements(
            ax,
            title=PlotUtils.map_model_id(self.model_id),
            xlabel='Signed Error (Predicted − Actual)',
            ylabel='Frequency',
            colors=colors
        )
        plt.tight_layout()
        if path:
            filename = PlotUtils.format_save_path(
                path=path,
                model_id=self.model_id,
                plot_directory="evaluation_result/signed_error_distribution",
                plot_name="signed_error_distribution",
                exp=self.exp,
                sub_exp=self.sub_exp
            )
            plt.savefig(filename, dpi=300, bbox_inches='tight', facecolor='white', edgecolor='none')

        if verbose:
            plt.show()
        else:
            plt.close()
        
        # 3. Error vs Actual Count
        fig, ax = plt.subplots(figsize=fig_size)
        ax.scatter(actual, absolute_error, alpha=0.3, color=colors['tenth'], s=30, edgecolors='white', linewidth=0.5)
        ax.axhline(0.5, color=colors['accent'], linestyle='--', label=f'Rounding Threshold (0.5)')
        print(absolute_error[0])

        count = np.sum(absolute_error > 0.5)
        total = len(absolute_error)
        pct = 100 * count / total

        ax.text(
            0.98, 0.02,  # bottom-right in axes coordinates
            f'{count}/{total} ({pct:.1f}%) predictions exceed threshold',
            transform=ax.transAxes,
            ha='right', va='bottom',
            fontsize=11,
            bbox=dict(boxstyle='round,pad=0.4', facecolor='white',
                    edgecolor=colors['text'], alpha=0.9)
        )
        
        ax.legend()
        PlotUtils._add_plot_enhancements(
            ax,
            # title=f'{title_prefix}:\nAbsolute Error vs Actual Count',
            title=PlotUtils.map_model_id(self.model_id),
            xlabel='Actual Count',
            ylabel='Absolute Error',
            colors=colors
        )
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        if path:
            filename = PlotUtils.format_save_path(
                path=path,
                model_id=self.model_id,
                plot_directory="evaluation_result/error_vs_actual_count",
                plot_name="error_vs_actual_count",
                exp=self.exp,
                sub_exp=self.sub_exp
            )
            plt.savefig(filename, dpi=300, bbox_inches='tight', facecolor='white', edgecolor='none')
            
        if verbose:
            plt.show()
        else:
            plt.close()
        
        # 4. Accuracy by Count (percentage correct for each count)
        from matplotlib.colors import Normalize
        import matplotlib.cm as cm

        unique_counts = np.unique(actual)
        accuracy_by_count = []
        sample_sizes = []
        ci_errors = []

        for count in unique_counts:
            mask = actual == count
            n = int(np.sum(mask))
            correct_mask = np.abs(predicted[mask] - actual[mask]) < 0.5
            correct = int(np.sum(correct_mask))
            accuracy = correct / n * 100
            accuracy_by_count.append(accuracy)
            sample_sizes.append(n)
            # Wilson 95% CI for a proportion
            p = correct / n
            z = 1.96
            denom = 1 + z**2 / n
            p_center = (p + z**2 / (2 * n)) / denom
            half_width = (z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2))) / denom
            ci_low  = max(0.0, (p_center - half_width) * 100)
            ci_high = min(100.0, (p_center + half_width) * 100)
            ci_errors.append((accuracy - ci_low, ci_high - accuracy))

        accuracy_arr = np.array(accuracy_by_count)
        ci_low_arr  = np.maximum(0.0, np.array([e[0] for e in ci_errors]))
        ci_high_arr = np.maximum(0.0, np.array([e[1] for e in ci_errors]))
        overall_acc = float(np.mean(accuracy_arr))

        vmin = max(0,  accuracy_arr.min() - 5)
        vmax = min(100, accuracy_arr.max() + 5)
        norm = Normalize(vmin=vmin, vmax=vmax)
        cmap = cm.get_cmap('RdYlGn')
        bar_colors = cmap(norm(accuracy_arr))

        # Per-bar error bars and percentage labels stay readable up to roughly
        # twenty counts. Past that they overlap into a solid smear, so the
        # panel switches to a decluttered layout.
        dense = len(unique_counts) > dense_count_threshold

        fig, ax = plt.subplots(figsize=(fig_size[0]*0.9, fig_size[0] * 0.75))

        bars = ax.bar(
            unique_counts, accuracy_arr,
            alpha=0.88, color=bar_colors,
            edgecolor='none' if dense else 'white',
            linewidth=0.0 if dense else 0.8,
            zorder=3
        )

        # 95 % confidence intervals
        if not dense:
            ax.errorbar(
                unique_counts, accuracy_arr,
                yerr=[ci_low_arr, ci_high_arr],
                fmt='none', ecolor=colors['text'],
                elinewidth=1.2, capsize=3, capthick=1.2,
                alpha=0.7, zorder=4
            )
        elif dense_error_bars == 'band':
            ax.fill_between(
                unique_counts,
                np.maximum(0.0, accuracy_arr - ci_low_arr),
                np.minimum(100.0, accuracy_arr + ci_high_arr),
                color=colors['text'], alpha=0.16, linewidth=0,
                zorder=4, label='95% CI'
            )

        # Accuracy label on top of each bar, omitted once the bars are too
        # narrow for the text to sit above its own bar.
        if not dense:
            for bar, acc, n in zip(bars, accuracy_arr, sample_sizes):
                label_y = min(bar.get_height() + ci_high_arr[list(bars).index(bar)] + 1.5, 102)
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    label_y,
                    f'{acc:.0f}%',
                    ha='center', va='bottom',
                    fontsize=11, fontweight='bold',
                    color=colors['text']
                )
                # Sample-size label inside / below bar
                # ax.text(
                #     bar.get_x() + bar.get_width() / 2,
                #     1.5,
                #     f'n={n}',
                #     ha='center', va='bottom',
                #     fontsize=10, color='black',
                #     fontweight='bold', alpha=0.9
                # )

        # Overall mean accuracy reference line
        ax.axhline(
            overall_acc,
            color=colors['accent'], linestyle='--', linewidth=1.5,
            alpha=0.85, zorder=2,
            label=f'Overall mean: {overall_acc:.1f}%'
        )
        ax.legend(loc='upper right', framealpha=0.9, edgecolor=colors['text'], fontsize=12)

        # Colorbar
        sm = cm.ScalarMappable(cmap=cmap, norm=norm)
        sm.set_array([])
        cbar = fig.colorbar(sm, ax=ax, pad=0.02, fraction=0.03)
        cbar.set_label('Accuracy (%)', fontsize=13, color=colors['text'])
        cbar.ax.tick_params(labelsize=12, colors=colors['text'])
        cbar.outline.set_edgecolor(colors['text'])

        PlotUtils._add_plot_enhancements(
            ax,
            title=PlotUtils.map_model_id(self.model_id),
            xlabel='Actual Count',
            ylabel='Accuracy (%)',
            colors=colors
        )
        ax.set_ylim(0, 112)
        # Thin the ticks to roughly sixteen labels so 80 counts stay legible.
        tick_step = max(1, int(np.ceil(len(unique_counts) / 16)))
        ax.set_xticks(unique_counts[::tick_step])
        ax.grid(True, axis='y', alpha=0.3, zorder=0)
        ax.set_axisbelow(True)

        plt.tight_layout()
        if path:
            filename = PlotUtils.format_save_path(
                path=path,
                model_id=self.model_id,
                plot_directory="evaluation_result/accuracy_by_count",
                plot_name="accuracy_by_count",
                exp=self.exp,
                sub_exp=self.sub_exp
            )
            plt.savefig(filename, dpi=300, bbox_inches='tight', facecolor='white', edgecolor='none')

        if verbose:
            plt.show()
        else:
            plt.close()

    def plot_weber_analysis(
        self,
        model_predictions: Dict[str, List[List[int]]],
        weber_fractions: List[float] = [0.1, 0.15, 0.2, 0.25, 0.3],
        fig_size=(9, 6),
        path: str = None,
        verbose: bool = False
    ) -> None:
        """Compare Weber-law compliance across multiple models on a single plot.

        Args:
            model_predictions: mapping of model_id -> list of [predicted, actual] pairs.
                               Pass {self.model_id: predictions} for a single-model view.
        """
        colors = PlotUtils._configure_plot_style()
        model_ids = list(model_predictions.keys())
        model_colors = PlotUtils.get_model_colors(model_ids)

        # Fall back to a qualitative palette if a model is not in the colour map
        _fallback = plt.cm.tab10(np.linspace(0, 1, max(len(model_ids), 1)))
        palette = []
        fi = 0
        for mid in model_ids:
            registered = PlotUtils.get_model_colors([mid])
            if registered:
                palette.append(registered[0])
            else:
                palette.append(_fallback[fi % len(_fallback)])
                fi += 1

        # Compute compliance curves
        model_compliance: Dict[str, List[float]] = {}
        for mid, preds in model_predictions.items():
            arr = np.array(preds)
            pred_nz = arr[:, 0][arr[:, 1] > 0]
            actual_nz = arr[:, 1][arr[:, 1] > 0]
            rates = []
            for frac in weber_fractions:
                within = np.abs(pred_nz - actual_nz) <= frac * actual_nz
                rates.append(float(np.mean(within) * 100))
            model_compliance[mid] = rates

        fig, ax = plt.subplots(figsize=fig_size)

        markers = ['o', 's', '^', 'D', 'v', 'P', 'X', '*']
        for i, (mid, rates) in enumerate(model_compliance.items()):
            color = palette[i]
            marker = markers[i % len(markers)]
            label = PlotUtils.map_model_id(mid)

            ax.plot(
                weber_fractions, rates,
                marker=marker, linestyle='-',
                color=color, linewidth=2.2,
                markersize=9, markeredgecolor='white',
                markeredgewidth=1.2,
                label=label, zorder=3
            )

            # Annotate the terminal (rightmost) point with the compliance value
            ax.annotate(
                f'{rates[-1]:.1f}%',
                xy=(weber_fractions[-1], rates[-1]),
                xytext=(6, 0), textcoords='offset points',
                fontsize=9, color=color, fontweight='bold',
                va='center'
            )

        # Reference thresholds
        for threshold, ls, label in [(90, '--', '90 % threshold'), (80, ':', '80 % threshold')]:
            ax.axhline(threshold, color=colors['text'], linestyle=ls,
                       linewidth=1.0, alpha=0.45, zorder=1, label=label)

        # Shade the 'good' region (≥ 90 %)
        ax.axhspan(90, 105, color='green', alpha=0.04, zorder=0)

        # X-axis: label each fraction as a percentage string
        ax.set_xticks(weber_fractions)
        ax.set_xticklabels([f'{int(f * 100)}%' for f in weber_fractions], fontsize=11)

        # Y-axis ticks at every 5 %
        y_min = max(0, min(min(r) for r in model_compliance.values()) - 5)
        y_max = 105
        ax.set_ylim(y_min, y_max)
        ax.set_yticks(np.arange(int(y_min // 5) * 5, y_max + 1, 5))

        ax.grid(True, axis='y', alpha=0.3, zorder=0)
        ax.set_axisbelow(True)

        legend = ax.legend(
            loc='lower right', frameon=True, fancybox=False,
            shadow=False, framealpha=0.95, edgecolor=colors['text'],
            fontsize=11
        )
        legend.get_frame().set_facecolor('white')

        PlotUtils._add_plot_enhancements(
            ax,
            title=None,
            xlabel='Weber Fraction (tolerance window)',
            ylabel='Compliance Rate (%)',
            colors=colors
        )

        plt.tight_layout()
        if path:
            filename = PlotUtils.format_save_path(
                path=path,
                model_id='all',
                plot_directory="evaluation_result/weber_analysis",
                plot_name="compliance_vs_fraction",
                exp=self.exp,
                sub_exp=self.sub_exp
            )
            plt.savefig(filename, dpi=300, bbox_inches='tight', facecolor='white', edgecolor='none')
        if verbose:
            plt.show()
        else:
            plt.close()

    def save_weber_compliance_table(
        self,
        model_predictions: Dict[str, List[List[int]]],
        weber_fractions: List[float] = [0.1, 0.15, 0.2, 0.25, 0.3],
        path: str = None,
        verbose: bool = False
    ) -> Dict[str, Any]:
        """Compute per-count Weber-law compliance for each model and save to JSON.

        For each model and each actual count, records the fraction of predictions
        that fall within each Weber tolerance window.  Also records the pooled
        overall compliance (non-zero actuals only) to match plot_weber_analysis.

        Args:
            model_predictions: mapping of model_id -> list of [predicted, actual] pairs.
            weber_fractions: tolerance windows to evaluate.
            path: root save directory (uses format_save_path convention).
            verbose: if True, print the save path.

        Returns:
            Nested dict keyed by model_id with per_count and overall compliance.
        """
        def _to_py(o):
            if isinstance(o, (np.floating,)):
                return float(o)
            if isinstance(o, (np.integer,)):
                return int(o)
            if isinstance(o, (np.ndarray, list, tuple)):
                return [_to_py(x) for x in list(o)]
            return o

        all_results: Dict[str, Any] = {}

        for mid, preds in model_predictions.items():
            arr = np.array(preds)
            predicted = arr[:, 0]
            actual = arr[:, 1]

            # Per-count compliance
            per_count: Dict[str, Any] = {}
            unique_counts = sorted(int(c) for c in np.unique(actual))
            for count in unique_counts:
                if count == 0:
                    continue  # Weber fraction undefined for zero
                mask = actual == count
                pred_c = predicted[mask]
                act_c = actual[mask]
                n = int(np.sum(mask))
                count_entry: Dict[str, Any] = {"n": n}
                for frac in weber_fractions:
                    within = np.abs(pred_c - act_c) <= frac * act_c
                    count_entry[f"{frac:.2f}"] = round(float(np.mean(within) * 100), 4)
                per_count[str(count)] = count_entry

            # Overall compliance (non-zero actuals, matching plot_weber_analysis)
            nz_mask = actual > 0
            pred_nz = predicted[nz_mask]
            actual_nz = actual[nz_mask]
            overall: Dict[str, float] = {}
            for frac in weber_fractions:
                within = np.abs(pred_nz - actual_nz) <= frac * actual_nz
                overall[f"{frac:.2f}"] = round(float(np.mean(within) * 100), 4)

            model_result = {
                "model_id": mid,
                "weber_fractions": weber_fractions,
                "per_count": per_count,
                "overall": overall,
            }
            all_results[mid] = model_result

            if path:
                filename = PlotUtils.format_save_path(
                    path=path,
                    model_id=mid,
                    plot_directory="evaluation_result/weber_analysis",
                    plot_name="weber_compliance_table",
                    exp=self.exp,
                    sub_exp=self.sub_exp,
                    file_extension="json"
                )
                serializable = _to_py(model_result)
                with open(filename, "w") as f:
                    json.dump(serializable, f, indent=2)
                if verbose:
                    print(f"Saved Weber compliance table to: {filename}")

        return all_results

    def create_summary_report(
        self,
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
            report_filepath = PlotUtils.format_save_path(
                path=path,
                model_id=self.model_id,
                plot_directory="evaluation_result/summary_report",
                plot_name="summary_report",
                exp=self.exp,
                sub_exp=self.sub_exp,
                file_extension='txt'
            )
            # report_filename = f"{model_id}_summary_report.txt"
            # report_filepath = os.path.join(path, report_filename)
            
            try:
                with open(report_filepath, 'w', encoding='utf-8') as f:
                    for line in report_lines:
                        f.write(line + '\n')
                
                if verbose:
                    print(f"\nSummary report saved to: {report_filepath}")
                    
            except Exception as e:
                print(f"Error saving summary report: {e}")

    def calculate_performance_metrics(
        self,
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

    def format_comprehensive_evaluation_results(self, data_config, save=True, verbose=True):
        """Generate all comprehensive evaluation results by calling individual plot methods."""
        
        raw_predictions, _, _ = self.load_evaluation_results()
        
        if save:
            path = self.save_path
        else:
            path = None


        # Error analysis
        self.plot_error_analysis(
            predictions=raw_predictions,
            fig_size=(6, 6),
            title_prefix=f"{PlotUtils.map_model_id(self.model_id)}",
            path=path,
            verbose=verbose
        )

        # Weber law analysis
        self.plot_weber_analysis(
            model_predictions={self.model_id: raw_predictions},
            fig_size=(6, 6),
            path=path,
            verbose=verbose
        )

        self.save_weber_compliance_table(
            model_predictions={self.model_id: raw_predictions},
            path=path,
            verbose=verbose
        )

        # Get metrics for the report
        metrics = self.calculate_performance_metrics(
            predictions=raw_predictions,
            title_prefix=f"{PlotUtils.map_model_id(self.model_id)}:\n",
            verbose=verbose
        )

        self.create_summary_report(
            model_id=self.model_id,
            predictions=raw_predictions,
            data_config=data_config,
            metrics=metrics,
            path=path,
            verbose=verbose
        )


    ################################################################################
    # Format comprehensive evaluation results
    ################################################################################    
    def calculate_statistical_metrics(
        self,
        accuracies: List[float],
        save: bool = False,
        save_path: Optional[str] = None,
        filename: str = "stat_metrics.json",
        verbose: bool = False,
        dropna: bool = True,
        require_consistent_scale: bool = True  # enforce either all <=1 or all in [0,100]
    ) -> Dict[str, Any]:
        """
        Calculate comprehensive statistical metrics for model test accuracies.

        Args:
            accuracies: List of accuracy values (either all in [0,1] or all in [0,100])
            save: If True, persist metrics to disk
            save_path: Directory to save data (created if missing). Defaults to current dir if None
            filename: Output filename for saved metrics (JSON)
            verbose: If True, print save path and basic info
            dropna: If True, drop NaN/inf values; else raise if any non-finite values are present
            require_consistent_scale: If True, raise if the list mixes [0,1] and [0,100] scales

        Returns:
            Dictionary containing various statistical metrics. Values that are
            undefined for the given input (e.g., std for n<2) are set to None.
        """
        a = np.asarray(accuracies, dtype=float)

        # Handle NaNs/inf
        if dropna:
            a = a[np.isfinite(a)]
        elif not np.all(np.isfinite(a)):
            raise ValueError("Input contains non-finite values and dropna=False.")

        n = a.size
        if n == 0:
            raise ValueError("No valid accuracy values provided after filtering.")

        # Optional sanity check on scale: either all <=1 (fraction) or mostly <=100 with some >1 (percent)
        if require_consistent_scale:
            any_gt1 = np.any(a > 1.0)
            any_le1 = np.any((a >= 0) & (a <= 1.0))
            any_gt100 = np.any(a > 100.0)
            if any_gt100 or (any_gt1 and any_le1):
                raise ValueError("Accuracies appear to mix scales or exceed 100. Ensure all in [0,1] or all in [0,100].")

        mean = float(np.mean(a))
        med = float(np.median(a))
        min_v = float(np.min(a))
        max_v = float(np.max(a))
        q25 = float(np.percentile(a, 25))
        q75 = float(np.percentile(a, 75))
        iqr = q75 - q25
        rng = max_v - min_v

        # Stats requiring n>=2
        if n >= 2:
            std = float(np.std(a, ddof=1))
            var = float(np.var(a, ddof=1))
            # Use unbiased (bias=False) and excess kurtosis (fisher=True)
            skew = float(stats.skew(a, bias=False, nan_policy='omit'))
            kurt = float(stats.kurtosis(a, fisher=True, bias=False, nan_policy='omit'))

            # Coefficient of variation
            cv = (std / mean) if mean != 0 else None

            # 95% CI for the mean (t-based). If std==0 -> degenerate CI at the mean.
            if std == 0.0:
                ci95 = (mean, mean)
            else:
                se = stats.sem(a, ddof=1, nan_policy='omit')
                df = n - 1
                tcrit = stats.t.ppf(0.975, df=df)
                ci95 = (mean - tcrit * se, mean + tcrit * se)
                ci95 = (float(ci95[0]), float(ci95[1]))
        else:
            std = var = None
            skew = kurt = None
            cv = None
            ci95 = None

        metrics = {
            "count": int(n),
            "mean": mean,
            "median": med,
            "std": std,
            "variance": var,
            "min": min_v,
            "max": max_v,
            "range": rng,
            "q25": q25,
            "q75": q75,
            "iqr": iqr,
            "skewness": skew,
            "kurtosis": kurt,
            "coefficient_of_variation": cv,
            "confidence_interval_95": ci95,
        }

        if save:
            out_dir = PlotUtils.format_save_path(
                path=save_path,
                model_id=self.model_id,
                plot_directory="evaluation_result/stat_metrics",
                plot_name="stat_metrics",
                exp=self.exp,
                sub_exp=self.sub_exp,
                file_extension="json"
            )
            os.makedirs(out_dir, exist_ok=True)
            out_file = os.path.join(out_dir, filename)

            def _to_py(o):
                if isinstance(o, (np.floating,)):
                    return float(o)
                if isinstance(o, (np.integer,)):
                    return int(o)
                if isinstance(o, (np.ndarray, list, tuple)):
                    return [ _to_py(x) for x in list(o) ]
                return o

            metrics_to_save = {k: _to_py(v) for k, v in metrics.items()}
            with open(out_file, "w") as f:
                json.dump(metrics_to_save, f, indent=2)
            if verbose:
                print(f"Saved statistical metrics to: {out_file}")

        return metrics

    def print_statistical_summary(
        self, 
        metrics: Dict[str, float]
    ) -> None:
        """Print a formatted statistical summary of accuracies."""
        print("=" * 50)
        print("STATISTICAL SUMMARY OF MODEL ACCURACIES")
        print("=" * 50)
        print(f"Count:                {metrics['count']}")
        print(f"Mean:                 {metrics['mean']:.4f}")
        print(f"Median:               {metrics['median']:.4f}")
        print(f"Standard Deviation:   {metrics['std']:.4f}")
        print(f"Variance:             {metrics['variance']:.4f}")
        print(f"Minimum:              {metrics['min']:.4f}")
        print(f"Maximum:              {metrics['max']:.4f}")
        print(f"Range:                {metrics['range']:.4f}")
        print(f"25th Percentile:      {metrics['q25']:.4f}")
        print(f"75th Percentile:      {metrics['q75']:.4f}")
        print(f"IQR:                  {metrics['iqr']:.4f}")
        print(f"Skewness:             {metrics['skewness']:.4f}")
        print(f"Kurtosis:             {metrics['kurtosis']:.4f}")
        print(f"Coeff. of Variation:  {metrics['coefficient_of_variation']:.4f}")
        print(f"95% Confidence Int.:  ({metrics['confidence_interval_95'][0]:.4f}, {metrics['confidence_interval_95'][1]:.4f})")

    def plot_qq_normal(
            self,
            accuracies: List[float],
            figsize: tuple = (8, 6),
            save: bool = False,
            save_path: str = None,
            filename: str = "qq_plot.png",
            verbose: bool = False
    ) -> None:
        """Create a Q-Q plot to check for normality.

        Args:
            accuracies: List of accuracies
            figsize: Matplotlib figure size
            save: If True, save the plot image
            save_path: Directory to save the image (created if missing). Defaults to current dir if None
            filename: Output image filename
            verbose: If True, print save path
        """
        colors = PlotUtils._configure_plot_style()

        plt.figure(figsize=figsize)
        stats.probplot(accuracies, dist="norm", plot=plt, fit=True)

        PlotUtils._add_plot_enhancements(
            plt.gca(),
            # 'Q-Q Plot: Testing for Normal Distribution',
            title=None,
            xlabel='Theoretical Quantiles',
            ylabel='Sample Quantiles',
            colors=colors
        )
        plt.grid(True, alpha=0.3)
        plt.tight_layout()

        if save_path:
            filename = PlotUtils.format_save_path(
                path=save_path,
                model_id=self.model_id,
                plot_directory="evaluation_result/qq_plot",
                plot_name="qq_plot",
                exp=self.exp,
                sub_exp=self.sub_exp
            )

            plt.savefig(filename, dpi=300, bbox_inches='tight', facecolor='white', edgecolor='none')

        if verbose:
            plt.show()
        else:
            plt.close()

    def comprehensive_analysis(self, save: bool, verbose: bool) -> None:
        """Run a comprehensive analysis with all visualizations."""
        
        if save:
            path = self.save_path
        else:
            path = None


        _, _, accuracies = self.load_evaluation_results()

        metrics = self.calculate_statistical_metrics(
            accuracies,
            save=save, 
            save_path=path,
            verbose=verbose
        )

        if verbose:
            self.print_statistical_summary(metrics)

        # Generate all plots
        self.plot_qq_normal(
            accuracies,
            figsize=(6, 6),
            save=save,
            save_path=path,
            verbose=verbose
        )

        return accuracies


class ModelComparisonFormatter:

    def __init__(self, exp: int, sub_exp: int, save_path: str = None):
        self.exp = exp
        self.sub_exp = sub_exp
        self.save_path = save_path

    def plot_weber_analysis(
        self,
        model_ids: List[str],
        weber_fractions: List[float] = [0.1, 0.15, 0.2, 0.25, 0.3],
        fig_size=(9, 6),
        path: str = None,
        verbose: bool = False
    ) -> None:
        """Load predictions for each model and produce a combined Weber compliance plot."""
        model_predictions: Dict[str, List[List[int]]] = {}
        for model_id in model_ids:
            formatter = EvaluationResultFormatter(
                exp=self.exp,
                sub_exp=self.sub_exp,
                model_id=model_id,
            )
            raw_predictions, _, _ = formatter.load_evaluation_results()
            model_predictions[model_id] = raw_predictions

        # Delegate to the single shared plot implementation.
        # We piggy-back on a temporary formatter just for exp/sub_exp context.
        _tmp = EvaluationResultFormatter(
            exp=self.exp, sub_exp=self.sub_exp, model_id='all'
        )
        _tmp.plot_weber_analysis(
            model_predictions=model_predictions,
            weber_fractions=weber_fractions,
            fig_size=fig_size,
            path=path if path is not None else self.save_path,
            verbose=verbose,
        )

    def calculate_statistical_metrics(
        self,
        accuracies: List[float],
        save: bool = False,
        save_path: Optional[str] = None,
        filename: str = "stat_metrics.json",
        verbose: bool = False,
        dropna: bool = True,
        require_consistent_scale: bool = True  # enforce either all <=1 or all in [0,100]
    ) -> Dict[str, Any]:
        """
        Calculate comprehensive statistical metrics for model test accuracies.

        Args:
            accuracies: List of accuracy values (either all in [0,1] or all in [0,100])
            save: If True, persist metrics to disk
            save_path: Directory to save data (created if missing). Defaults to current dir if None
            filename: Output filename for saved metrics (JSON)
            verbose: If True, print save path and basic info
            dropna: If True, drop NaN/inf values; else raise if any non-finite values are present
            require_consistent_scale: If True, raise if the list mixes [0,1] and [0,100] scales

        Returns:
            Dictionary containing various statistical metrics. Values that are
            undefined for the given input (e.g., std for n<2) are set to None.
        """
        a = np.asarray(accuracies, dtype=float)

        # Handle NaNs/inf
        if dropna:
            a = a[np.isfinite(a)]
        elif not np.all(np.isfinite(a)):
            raise ValueError("Input contains non-finite values and dropna=False.")

        n = a.size
        if n == 0:
            raise ValueError("No valid accuracy values provided after filtering.")

        # Optional sanity check on scale: either all <=1 (fraction) or mostly <=100 with some >1 (percent)
        if require_consistent_scale:
            any_gt1 = np.any(a > 1.0)
            any_le1 = np.any((a >= 0) & (a <= 1.0))
            any_gt100 = np.any(a > 100.0)
            if any_gt100 or (any_gt1 and any_le1):
                raise ValueError("Accuracies appear to mix scales or exceed 100. Ensure all in [0,1] or all in [0,100].")

        mean = float(np.mean(a))
        med = float(np.median(a))
        min_v = float(np.min(a))
        max_v = float(np.max(a))
        q25 = float(np.percentile(a, 25))
        q75 = float(np.percentile(a, 75))
        iqr = q75 - q25
        rng = max_v - min_v

        # Stats requiring n>=2
        if n >= 2:
            std = float(np.std(a, ddof=1))
            var = float(np.var(a, ddof=1))
            # Use unbiased (bias=False) and excess kurtosis (fisher=True)
            skew = float(stats.skew(a, bias=False, nan_policy='omit'))
            kurt = float(stats.kurtosis(a, fisher=True, bias=False, nan_policy='omit'))

            # Coefficient of variation
            cv = (std / mean) if mean != 0 else None

            # 95% CI for the mean (t-based). If std==0 -> degenerate CI at the mean.
            if std == 0.0:
                ci95 = (mean, mean)
            else:
                se = stats.sem(a, ddof=1, nan_policy='omit')
                df = n - 1
                tcrit = stats.t.ppf(0.975, df=df)
                ci95 = (mean - tcrit * se, mean + tcrit * se)
                ci95 = (float(ci95[0]), float(ci95[1]))
        else:
            std = var = None
            skew = kurt = None
            cv = None
            ci95 = None

        metrics = {
            "count": int(n),
            "mean": mean,
            "median": med,
            "std": std,
            "variance": var,
            "min": min_v,
            "max": max_v,
            "range": rng,
            "q25": q25,
            "q75": q75,
            "iqr": iqr,
            "skewness": skew,
            "kurtosis": kurt,
            "coefficient_of_variation": cv,
            "confidence_interval_95": ci95,
        }

        if save:
            out_dir = save_path or "."
            os.makedirs(out_dir, exist_ok=True)
            out_file = os.path.join(out_dir, filename)

            def _to_py(o):
                if isinstance(o, (np.floating,)):
                    return float(o)
                if isinstance(o, (np.integer,)):
                    return int(o)
                if isinstance(o, (np.ndarray, list, tuple)):
                    return [ _to_py(x) for x in list(o) ]
                return o

            metrics_to_save = {k: _to_py(v) for k, v in metrics.items()}
            with open(out_file, "w") as f:
                json.dump(metrics_to_save, f, indent=2)
            if verbose:
                print(f"Saved statistical metrics to: {out_file}")

        return metrics

    def calculate_comparative_statistics(self, model_accuracies: Dict[str, List[float]], path: str = "") -> Dict[str, Any]:
        """
        Calculate comparative statistics between multiple models.
        
        Args:
            model_accuracies: Dictionary with model names as keys and accuracy lists as values
        
        Returns:
            Dictionary containing comparative statistics
        """
        model_names = list(model_accuracies.keys())
        
        # Basic statistics for each model
        individual_stats = {}
        for model, accuracies in model_accuracies.items():
            individual_stats[model] = self.calculate_statistical_metrics(accuracies)
        
        # Pairwise comparisons
        pairwise_comparisons = {}
        for model1, model2 in combinations(model_names, 2):
            acc1 = np.array(model_accuracies[model1])
            acc2 = np.array(model_accuracies[model2])
            
            # T-test (assuming normal distribution)
            t_stat, t_pvalue = stats.ttest_ind(acc1, acc2)
            
            # Mann-Whitney U test (non-parametric)
            u_stat, u_pvalue = stats.mannwhitneyu(acc1, acc2, alternative='two-sided')
            
            # Effect size (Cohen's d)
            pooled_std = np.sqrt(((len(acc1) - 1) * np.var(acc1, ddof=1) + 
                                (len(acc2) - 1) * np.var(acc2, ddof=1)) / 
                                (len(acc1) + len(acc2) - 2))
            cohens_d = (np.mean(acc1) - np.mean(acc2)) / pooled_std
            
            pairwise_comparisons[f"{model1}_vs_{model2}"] = {
                'mean_difference': np.mean(acc1) - np.mean(acc2),
                't_statistic': t_stat,
                't_pvalue': t_pvalue,
                'mann_whitney_u': u_stat,
                'mann_whitney_pvalue': u_pvalue,
                'cohens_d': cohens_d,
                'effect_size_interpretation': self.interpret_cohens_d(cohens_d)
            }
        
        # ANOVA test (if more than 2 models)
        anova_results = None
        if len(model_names) > 2:
            accuracy_groups = [model_accuracies[model] for model in model_names]
            f_stat, anova_pvalue = stats.f_oneway(*accuracy_groups)
            anova_results = {
                'f_statistic': f_stat,
                'p_value': anova_pvalue,
                'significant': anova_pvalue < 0.05
            }
        
        # Ranking
        model_rankings = self.rank_models(model_accuracies)
        
        results = {
            'individual_statistics': individual_stats,
            'pairwise_comparisons': pairwise_comparisons,
            'anova_results': anova_results,
            'model_rankings': model_rankings
        }

        # save these statistical results
        if path:
            filename = PlotUtils.format_save_path(
                path=path,
                model_id='all',
                plot_directory="evaluation_result_all",
                plot_name="individual_stats",
                exp=self.exp,
                sub_exp=self.sub_exp,
                file_extension="json"
            )
            with open(filename, 'w') as f:
                json.dump(individual_stats, f, indent=2)

            filename = PlotUtils.format_save_path(
                path=path,
                model_id='all',
                plot_directory="evaluation_result_all",
                plot_name="pairwise_comparisons",
                exp=self.exp,
                sub_exp=self.sub_exp,
                file_extension="json"
            )
            with open(filename, 'w') as f:
                json.dump(pairwise_comparisons, f, indent=2)

            filename = PlotUtils.format_save_path(
                path=path,
                model_id='all',
                plot_directory="evaluation_result_all",
                plot_name="anova_results",
                exp=self.exp,
                sub_exp=self.sub_exp,
                file_extension="json"
            )
            anova_results['significant'] = (bool(anova_results.get('significant')))
            with open(filename, 'w') as f:
                json.dump(anova_results, f, indent=2)

            filename = PlotUtils.format_save_path(
                path=path,
                model_id='all',
                plot_directory="evaluation_result_all",
                plot_name="model_rankings",
                exp=self.exp,
                sub_exp=self.sub_exp,
                file_extension="json"
            )
            with open(filename, 'w') as f:
                json.dump(model_rankings, f, indent=2)


        return results

    def interpret_cohens_d(self, cohens_d: float) -> str:
        """Interpret Cohen's d effect size."""
        abs_d = abs(cohens_d)
        if abs_d < 0.2:
            return "negligible"
        elif abs_d < 0.5:
            return "small"
        elif abs_d < 0.8:
            return "medium"
        else:
            return "large"

    def rank_models(self, model_accuracies: Dict[str, List[float]]) -> Dict[str, Any]:
        """Rank models based on different criteria."""
        rankings = {}
        
        # Rank by mean accuracy
        mean_rankings = sorted(model_accuracies.items(), key=lambda x: np.mean(x[1]), reverse=True)
        rankings['by_mean'] = [model for model, _ in mean_rankings]
        
        # Rank by median accuracy
        median_rankings = sorted(model_accuracies.items(), key=lambda x: np.median(x[1]), reverse=True)
        rankings['by_median'] = [model for model, _ in median_rankings]
        
        # Rank by consistency (lowest std deviation)
        consistency_rankings = sorted(model_accuracies.items(), key=lambda x: np.std(x[1], ddof=1))
        rankings['by_consistency'] = [model for model, _ in consistency_rankings]
        
        # Rank by worst-case performance (highest minimum)
        worst_case_rankings = sorted(model_accuracies.items(), key=lambda x: np.min(x[1]), reverse=True)
        rankings['by_worst_case'] = [model for model, _ in worst_case_rankings]
        
        return rankings

    def print_comparative_summary(self, model_accuracies: Dict[str, List[float]]) -> None:
        """Print a comprehensive comparative summary."""
        comp_stats = self.calculate_comparative_statistics(model_accuracies)
        
        print("=" * 70)
        print("COMPARATIVE ANALYSIS OF MODEL ACCURACIES")
        print("=" * 70)
        
        # Individual model statistics
        print("\n📊 INDIVIDUAL MODEL STATISTICS")
        print("-" * 50)
        for model, stats in comp_stats['individual_statistics'].items():
            print(f"\n{model.upper()}:")
            print(f"  Mean: {stats['mean']:.4f} ± {stats['std']:.4f}")
            print(f"  Median: {stats['median']:.4f}")
            print(f"  Range: [{stats['min']:.4f}, {stats['max']:.4f}]")
            print(f"  CV: {stats['coefficient_of_variation']:.4f}")
        
        # Rankings
        print("\n🏆 MODEL RANKINGS")
        print("-" * 50)
        rankings = comp_stats['model_rankings']
        print(f"By Mean Accuracy: {' > '.join(rankings['by_mean'])}")
        print(f"By Median Accuracy: {' > '.join(rankings['by_median'])}")
        print(f"By Consistency: {' > '.join(rankings['by_consistency'])}")
        print(f"By Worst-case: {' > '.join(rankings['by_worst_case'])}")
        
        # Pairwise comparisons
        print("\n🔍 PAIRWISE COMPARISONS")
        print("-" * 50)
        for comparison, results in comp_stats['pairwise_comparisons'].items():
            model1, model2 = comparison.split('_vs_')
            print(f"\n{model1} vs {model2}:")
            print(f"  Mean Difference: {results['mean_difference']:+.4f}")
            print(f"  T-test p-value: {results['t_pvalue']:.4f} {'*' if results['t_pvalue'] < 0.05 else ''}")
            print(f"  Mann-Whitney p-value: {results['mann_whitney_pvalue']:.4f} {'*' if results['mann_whitney_pvalue'] < 0.05 else ''}")
            print(f"  Effect Size (Cohen's d): {results['cohens_d']:.4f} ({results['effect_size_interpretation']})")
        
        # ANOVA results
        if comp_stats['anova_results']:
            print("\n📈 ANOVA RESULTS")
            print("-" * 50)
            anova = comp_stats['anova_results']
            print(f"F-statistic: {anova['f_statistic']:.4f}")
            print(f"P-value: {anova['p_value']:.4f} {'*' if anova['significant'] else ''}")
            print(f"Significant difference: {'Yes' if anova['significant'] else 'No'}")
        
        print("\n* indicates statistical significance (p < 0.05)")

    def plot_comparative_boxplot(self, model_accuracies: Dict[str, List[float]], figsize: tuple = (12, 8), path: str = None, verbose: bool = True) -> None:
        """Create comparative boxplots for multiple models."""
        model_accuracies = {k: [v * 100 for v in values] for k, values in model_accuracies.items()}

        plt.figure(figsize=figsize)
        
        models = list(model_accuracies.keys())
        accuracies = list(model_accuracies.values())
        
        box_plot = plt.boxplot(accuracies, labels=models, patch_artist=True)
        
        # Color each box differently
        colors = PlotUtils.get_model_colors(models)
        for patch, color in zip(box_plot['boxes'], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)
        
        PlotUtils._add_plot_enhancements(
            ax=plt.gca(),
            # title=f'Comparative Boxplot of Model Accuracies',
            title=None,
            xlabel='Models',
            ylabel='Accuracy',
            colors=PlotUtils._configure_plot_style()
        )

        plt.tight_layout()
        if path:
            filename = PlotUtils.format_save_path(
                path=path,
                model_id='all',
                plot_directory="evaluation_result_all",
                plot_name="comparative_boxplot",
                exp=self.exp,
                sub_exp=self.sub_exp
            )
            plt.savefig(filename, dpi=300, bbox_inches='tight', facecolor='white', edgecolor='none')

        if verbose:
            plt.show()
        else:
            plt.close()

    def plot_comparative_histogram(self, model_accuracies: Dict[str, List[float]], bins: int = 20, figsize: tuple = (14, 8), path: str = None, verbose: bool = True) -> None:
        """Create overlapping histograms for multiple models."""
        plt.figure(figsize=figsize)
        
        models = list(model_accuracies.keys())
        colors = PlotUtils.get_model_colors(models)
        
        for i, (model, accuracies) in enumerate(model_accuracies.items()):
            plt.hist(accuracies, bins=bins, alpha=0.6, label=model, 
                    color=colors[i], edgecolor='black', linewidth=0.5)

        PlotUtils._add_plot_enhancements(
            ax=plt.gca(),
            # title=f'Comparative Distribution of Model Accuracies',
            title=None,
            xlabel='Accuracy',
            ylabel='Frequency',
            colors=PlotUtils._configure_plot_style()
        )
        plt.legend()

        plt.tight_layout()
        plt.show()

    def plot_comparative_violin(self, model_accuracies: Dict[str, List[float]], figsize: tuple = (12, 8), path: str = None, verbose: bool = True) -> None:
        """Create comparative violin plots for multiple models."""
        plt.figure(figsize=figsize)
        
        models = list(model_accuracies.keys())
        accuracies = list(model_accuracies.values())
        positions = range(1, len(models) + 1)
        
        violin_parts = plt.violinplot(accuracies, positions=positions, widths=0.7, 
                                    showmeans=True, showmedians=True)
        
        # Color each violin differently
        colors = plt.cm.Dark2(np.linspace(0, 1, len(models)))
        for i, pc in enumerate(violin_parts['bodies']):
            pc.set_facecolor(colors[i])
            pc.set_alpha(0.7)
        
        PlotUtils._add_plot_enhancements(
            ax=plt.gca(),
            # title=f'Comparative Violin Plot of Model Accuracies',
            title=None,
            xlabel='Models',
            ylabel='Accuracy',
            colors=PlotUtils._configure_plot_style()
        )
        plt.xticks(positions, models, rotation=45)
        plt.tight_layout()
        plt.show()

    def plot_mean_comparison_bar(self, model_accuracies: Dict[str, List[float]], figsize: tuple = (12, 8), path: str = None, verbose: bool = True) -> None:
        """Create a bar plot comparing mean accuracies with error bars."""
        model_accuracies = {k: [v * 100 for v in values] for k, values in model_accuracies.items()}

        plt.figure(figsize=figsize)
        
        models = list(model_accuracies.keys())
        means = [np.mean(accs) for accs in model_accuracies.values()]
        stds = [np.std(accs, ddof=1) for accs in model_accuracies.values()]
        
        colors = PlotUtils.get_model_colors(models)
        bars = plt.bar(models, means, yerr=stds, capsize=5, alpha=0.8, color=colors, 
                    edgecolor='black', linewidth=1)
        
        # Add value labels on bars
        for bar, mean, std in zip(bars, means, stds):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + std + 0.001,
                    f'{mean:.3f}', ha='center', va='bottom', fontweight='bold')
        
        PlotUtils._add_plot_enhancements(
            ax=plt.gca(),
            # title=f'Mean Accuracy Comparison with Standard Deviation',
            title=None,
            xlabel='Models',
            ylabel='Mean Accuracy',
            colors=PlotUtils._configure_plot_style()
        )
        plt.tight_layout()
        if path:
            filename = PlotUtils.format_save_path(
                path=path,
                model_id='all',
                plot_directory="evaluation_result_all",
                plot_name="mean_comparison_bar",
                exp=self.exp,
                sub_exp=self.sub_exp
            )
            plt.savefig(filename, dpi=300, bbox_inches='tight', facecolor='white', edgecolor='none')

        if verbose:
            plt.show()
        else:
            plt.close()

    def plot_performance_radar(self, model_accuracies: Dict[str, List[float]], figsize: tuple = (10, 10), path: str = None, verbose: bool = True) -> None:
        """Create a radar chart comparing different performance metrics."""
        metrics = ['Mean', 'Median', 'Min', 'Max', 'Consistency']
        
        fig, ax = plt.subplots(figsize=figsize, subplot_kw=dict(projection='polar'))
        
        angles = np.linspace(0, 2 * np.pi, len(metrics), endpoint=False).tolist()
        angles += angles[:1]  # Complete the circle
        
        # colors = plt.cm.tab10(np.linspace(0, 1, len(model_accuracies)))
        models = list(model_accuracies.keys())
        colors = PlotUtils.get_model_colors(models)
        
        for i, (model, accuracies) in enumerate(model_accuracies.items()):
            values = [
                np.mean(accuracies),
                np.median(accuracies),
                np.min(accuracies),
                np.max(accuracies),
                1 - (np.std(accuracies, ddof=1) / np.mean(accuracies))  # Consistency (1 - CV)
            ]
            values += values[:1]  # Complete the circle
            
            ax.plot(angles, values, 'o-', linewidth=2, label=model, color=colors[i])
            ax.fill(angles, values, alpha=0.15, color=colors[i])
        
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(metrics)
        PlotUtils._add_plot_enhancements(
            ax=plt.gca(),
            # title=f'Performance Radar Chart',
            title=None,
            xlabel='',
            ylabel='',
            colors=PlotUtils._configure_plot_style()
        )
        ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.0))
        ax.grid(True)
        
        plt.tight_layout()
        if path:
            filename = PlotUtils.format_save_path(
                path=path,
                model_id='all',
                plot_directory="evaluation_result_all",
                plot_name="performance_radar",
                exp=self.exp,
                sub_exp=self.sub_exp
            )
            plt.savefig(filename, dpi=300, bbox_inches='tight', facecolor='white', edgecolor='none')

        if verbose:
            plt.show()
        else:
            plt.close()

    def plot_accuracy_heatmap(
        self,
        model_accuracies: Dict[str, List[float]],
        vmin: Optional[float] = None,
        vmax: Optional[float] = None,
        figsize: Tuple[int, int] = (8, 7),
        path: Optional[str] = None,
        verbose: bool = True,
    ) -> None:

        colors = PlotUtils._configure_plot_style()

        annotate = True
        # Convert accuracies to a percentage
        model_accuracies = {k: [v * 100 for v in values] for k, values in model_accuracies.items()}
        lengths = {len(v) for v in model_accuracies.values()}

        n_cols = lengths.pop()

        fold_labels = [f"{i+1}" for i in range(n_cols)]

        df = pd.DataFrame.from_dict(model_accuracies, orient="index", columns=fold_labels)

        average_label = "Avg"
        df[average_label] = df.mean(axis=1)
        df = df.transpose()

        # Build masks for main and average row
        mask_main = pd.DataFrame(False, index=df.index, columns=df.columns)
        mask_avg = pd.DataFrame(True, index=df.index, columns=df.columns)
        mask_main.loc[average_label, :] = True     # hide AVG in main layer
        mask_avg.loc[average_label, :]  = False    # show only AVG in overlay

        # Shared normalization so colors are comparable
        norm = plt.Normalize(vmin=vmin if vmin is not None else df.to_numpy().min(),
                            vmax=vmax if vmax is not None else df.to_numpy().max())

        fig, ax = plt.subplots(figsize=figsize)

        # Base heatmap (everything except AVG)
        sns.heatmap(
            df, ax=ax, mask=mask_main, cmap="Blues", norm=norm,
            cbar=True, annot=annotate, fmt=".2f" if annotate else "",
            linewidths=0.5, linecolor="white", square=False
        )

        sns.heatmap(
            df, ax=ax, mask=mask_avg, cmap="Greens", norm=norm,
            cbar=False, annot=annotate, fmt=".2f" if annotate else "",
            linewidths=0.5, linecolor="white", square=False
        )

        # Visually separate the AVG row with a thicker line
        n_rows = df.shape[0]
        ax.hlines(n_rows-1, *ax.get_xlim(), colors='white', linewidth=2)

        PlotUtils._add_plot_enhancements(
            ax=plt.gca(),
            # title=f'Model Accuracies Heatmap',
            title=None,
            xlabel='Models',
            ylabel='Simulation',
            colors=colors
        )

        fig.tight_layout()

        if path:
            filename = PlotUtils.format_save_path(
                path=path,
                model_id='all',
                plot_directory="evaluation_result_all",
                plot_name="accuracy_heatmap",
                exp=self.exp,
                sub_exp=self.sub_exp
            )
            plt.savefig(filename, dpi=300, bbox_inches='tight', facecolor='white', edgecolor='none')

        if verbose:
            plt.show()
        else:
            plt.close()


    def comprehensive_comparative_analysis(self, model_accuracies: Dict[str, List[float]], save: bool = False, verbose: bool = True) -> None:
        """Run a comprehensive comparative analysis with all visualizations."""
        print("Running comprehensive comparative analysis...")

        if save:
            path = self.save_path
        else:
            path = None

        # Print comparative summary
        self.calculate_comparative_statistics(model_accuracies, path=path)
        
        if verbose:
            self.print_comparative_summary(model_accuracies)

        # Generate all comparative plots
        print("\nGenerating comparative visualizations...")
        self.plot_comparative_boxplot(model_accuracies, figsize=(6, 6), path=path, verbose=verbose)
        self.plot_mean_comparison_bar(model_accuracies, figsize=(6, 6), path=path, verbose=verbose)
        self.plot_performance_radar(model_accuracies, figsize=(6, 6), path=path, verbose=verbose)
        self.plot_accuracy_heatmap(model_accuracies, figsize=(6, 6), path=path, verbose=verbose)

        print("Comparative analysis complete!")