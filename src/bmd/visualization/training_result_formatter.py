import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from typing import List, Dict
from datetime import datetime

import os


from ..utils.utils import resolve_experiments_path
from ..utils.io import load_jsonl
from .plot_utils import PlotUtils

class TrainingResultFormatter:
    def __init__(self, exp: int, sub_exp: int, model_id: str, save_path: str = None):
        self.exp = exp
        self.sub_exp = sub_exp
        self.model_id = model_id
        self.save_path = save_path

    ################################################################################
    # Training history plotting methods
    ################################################################################
    def plot_loss_over_epochs(
        self,
        train_losses,
        valid_losses,
        fig_size=(10, 7),
        title="Training and Validation Loss",
        xlabel="Epoch",
        ylabel="Loss",
        path=None,
        verbose=True
    ):
        """Plot training and validation loss with professional academic styling."""
        assert len(train_losses) == len(valid_losses), "Train and validation losses must have the same length"
        
        # Configure professional styling
        colors = PlotUtils._configure_plot_style()
        
        fig, ax = plt.subplots(figsize=fig_size)
        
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
        
        # Clean data
        combined_df = combined_df.replace([np.inf, -np.inf], np.nan).dropna()
        
        # Create professional plot with error bands
        for data_type, color in [('Training', colors['main']), ('Validation', colors['second'])]:
            type_data = combined_df[combined_df['Type'] == data_type]
            if not type_data.empty:
                grouped = type_data.groupby(xlabel)[ylabel].agg(['mean', 'std']).reset_index()
                
                # Plot mean line
                ax.plot(
                    grouped[xlabel],
                    grouped['mean'],
                    color=color,
                    linewidth=2.5,
                    label=data_type,
                    alpha=0.9
                )
                
                # Add confidence interval
                ax.fill_between(
                    grouped[xlabel],
                    grouped['mean'] - grouped['std'],
                    grouped['mean'] + grouped['std'],
                    color=color,
                    alpha=0.15,
                    linewidth=0
                )

        # Apply professional enhancements
        PlotUtils._add_plot_enhancements(
            ax,
            PlotUtils.map_model_id(self.model_id),
            xlabel,
            ylabel,
            colors
        )
        
        # Professional legend
        legend = ax.legend(loc='upper right', frameon=True, fancybox=False, shadow=False, framealpha=0.9, edgecolor=colors['text'])
        legend.get_frame().set_facecolor('white')
        
        # Log scale with professional formatting
        ax.set_yscale('log')
        
        # Professional annotations
        n_runs = len(train_losses)
        ax.text(
            0.02, 0.98,
            f'{n_runs} runs',
            transform=ax.transAxes,
            fontsize=11,
            verticalalignment='top',
            bbox=dict(boxstyle='round,pad=0.4', facecolor='white', edgecolor=colors['text'], alpha=0.9)
        )

        # Final performance annotation - positioned to avoid legend overlap
        if not combined_df.empty:
            final_train = combined_df[combined_df['Type'] == 'Training'].groupby(xlabel)[ylabel].mean().iloc[-1]
            final_val = combined_df[combined_df['Type'] == 'Validation'].groupby(xlabel)[ylabel].mean().iloc[-1]
            
            # Position annotation in lower left to avoid legend on right
            ax.text(
                0.02, 0.02,
                f'Final: {final_train:.3f} (train), {final_val:.3f} (val)',
                transform=ax.transAxes,
                fontsize=10,
                horizontalalignment='left',
                verticalalignment='bottom',
                bbox=dict(boxstyle='round,pad=0.4', facecolor='white', edgecolor=colors['text'], alpha=0.9)
            )



        plt.tight_layout()

        if path:
            filename = PlotUtils.format_save_path(
                path=path,
                model_id=self.model_id,
                plot_directory="training_results/train_vs_valid_loss",
                plot_name="train_vs_valid_loss",
                exp=self.exp,
                sub_exp=self.sub_exp
            )

            plt.savefig(filename, dpi=300, bbox_inches='tight', facecolor='white', edgecolor='none')

        if verbose:
            plt.show()
        else:
            plt.close()


    def plot_accuracy_over_epochs(
        self,
        train_accuracies,
        valid_accuracies,
        fig_size=(10, 7),
        title="Training and Validation Accuracy",
        xlabel="Epoch",
        ylabel="Accuracy (%)",
        path=None,
        verbose=True
    ):
        """Plot training and validation accuracy with professional academic styling."""
        assert len(train_accuracies) == len(valid_accuracies), "Train and validation accuracies must have the same length"

        # Configure professional styling
        colors = PlotUtils._configure_plot_style()
        
        fig, ax = plt.subplots(figsize=fig_size)
        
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
        
        # Clean data
        combined_df = combined_df.replace([np.inf, -np.inf], np.nan).dropna()
        
        # Create professional plot with error bands
        for data_type, color in [('Training', colors['main']), ('Validation', colors['second'])]:
            type_data = combined_df[combined_df['Type'] == data_type]
            if not type_data.empty:
                grouped = type_data.groupby(xlabel)[ylabel].agg(['mean', 'std']).reset_index()
                
                # Plot mean line
                ax.plot(
                    grouped[xlabel],
                    grouped['mean'],
                    color=color,
                    linewidth=2.5,
                    label=data_type,
                    alpha=0.9
                )
                
                # Add confidence interval
                ax.fill_between(
                    grouped[xlabel],
                    grouped['mean'] - grouped['std'],
                    grouped['mean'] + grouped['std'],
                    color=color,
                    alpha=0.15,
                    linewidth=0
                )

        # Apply professional enhancements
        PlotUtils._add_plot_enhancements(
            ax,
            PlotUtils.map_model_id(self.model_id),
            xlabel,
            ylabel,
            colors
        )
        
        # Professional legend - positioned to avoid overlap
        legend = ax.legend(
            loc='lower right',
            frameon=True,
            fancybox=False,
            shadow=False,
            framealpha=0.9,
            edgecolor=colors['text'], # bbox_to_anchor=(1.0, 0.5))
        )
        legend.get_frame().set_facecolor('white')
        
        # Professional y-axis formatting for accuracy
        ax.set_ylim(0, 100)
        ax.axhline(y=50, color=colors['grid'], linestyle='--', alpha=0.6, linewidth=1)
        
        # Professional annotations - positioned to avoid legend
        n_runs = len(train_accuracies)
        ax.text(
            0.02, 0.98,
            f'{n_runs} runs',
            transform=ax.transAxes,
            fontsize=11,
            verticalalignment='top',
            bbox=dict(boxstyle='round,pad=0.4', facecolor='white', edgecolor=colors['text'], alpha=0.9)
        )

        # Final performance annotation - positioned to avoid legend overlap
        if not combined_df.empty:
            final_train = combined_df[combined_df['Type'] == 'Training'].groupby(xlabel)[ylabel].mean().iloc[-1]
            final_val = combined_df[combined_df['Type'] == 'Validation'].groupby(xlabel)[ylabel].mean().iloc[-1]
            
            # Position annotation in lower left to avoid legend on right
            ax.text(
                0.02, 0.02,
                f'Final: {final_train:.1f}% (train), {final_val:.1f}% (val)',
                transform=ax.transAxes,
                fontsize=10,
                horizontalalignment='left',
                verticalalignment='bottom',
                bbox=dict(boxstyle='round,pad=0.4', facecolor='white', edgecolor=colors['text'], alpha=0.9)
            )

        # Adjust layout to accommodate legend
        plt.tight_layout()
        plt.subplots_adjust(right=0.85)  # Make room for legend
        
        if path:
            filename = PlotUtils.format_save_path(
                path=path,
                model_id=self.model_id,
                plot_directory="training_results/train_vs_valid_accuracy",
                plot_name="train_vs_valid_accuracy",
                exp=self.exp,
                sub_exp=self.sub_exp
            )
            plt.savefig(filename, dpi=300, bbox_inches='tight', facecolor='white', edgecolor='none')

        if verbose:
            plt.show()
        else:
            plt.close()


    def load_training_history(self, exp: int = None, sub_exp: int = None):
        results_path = resolve_experiments_path(f"exp{exp}", f"exp{exp}-{sub_exp}", f"{self.model_id}", "results")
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


    def format_training_results(self, save=True, verbose=True):

        train_loss, valid_loss, train_accuracy, valid_accuracy = self.load_training_history(exp=self.exp, sub_exp=self.sub_exp)

        if save:
            path = self.save_path
        else:
            path = None

        self.plot_loss_over_epochs(
            train_loss,
            valid_loss,
            title=f"{PlotUtils.map_model_id(self.model_id)}:\nTraining and Validation Loss",
            fig_size=(6, 6),
            xlabel="Epoch",
            ylabel="Loss",
            path=path,
            verbose=verbose
        )

        self.plot_accuracy_over_epochs(
            train_accuracy,
            valid_accuracy,
            title=f"{PlotUtils.map_model_id(self.model_id)}:\nTraining and Validation Accuracy",
            fig_size=(7, 6),
            xlabel="Epoch",
            ylabel="Accuracy (%)",
            path=path,
            verbose=verbose
        )
    