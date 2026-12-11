import os
import matplotlib.pyplot as plt
from typing import List

class PlotUtils:

    model_mapping = {
        'FFNN': 'MLP',
        'CW_CNN': 'ConvCAPool',
        'SW_CNN': 'ConvSAPool',
        'CNN_LSTM': 'ConvLSTM',
        'CNN_tsaLSTM': 'ConvLSTM-LA',
        'MiniViT': 'ConvViT',
    }

    @staticmethod
    def _configure_plot_style():
        """Configure professional academic plot styling."""
        plt.style.use('default')
        
        # Professional academic color palette
        colors = {
            'main': "#0077BB",        # Professional blue
            'second': "firebrick",   # Professional orange
            'third': "#f5a71f",   # Professional orange
            'fourth': "#0077BB",  # Professional blue
            'fifth': "#8A38E7",    # Professional red
            'sixth': "#FFFFFF",    # Professional yellow
            'seventh': "#17BECF",  # Professional cyan
            'eighth': "#9C27B0",   # Professional purple
            'ninth': "#A5A5A5",    # Professional pink
            'tenth': "#23B42A",    # Professional coral
            'background': '#ffffff',   # Pure white background
            'grid': '#e0e0e0',        # Light gray grid
            'text': '#2e2e2e',        # Dark gray text
            'accent': "#db0f0f"       # Red for highlights
        }
        
        # Set professional parameters
        plt.rcParams.update({
            'font.family': 'serif',
            'font.serif': ['Computer Modern Roman', 'Times New Roman', 'DejaVu Serif'],
            'font.size': 16,
            'axes.linewidth': 1.0,
            'axes.edgecolor': colors['text'],
            'axes.facecolor': colors['background'],
            'axes.labelsize': 18,
            'axes.titlesize': 20,
            'figure.facecolor': 'white',
            'grid.alpha': 0.4,
            'grid.linewidth': 0.8,
            'lines.linewidth': 2.0,
            'lines.markersize': 4,
            'legend.fontsize': 15,
            'legend.framealpha': 0.9,
            'legend.edgecolor': colors['text'],
            'xtick.labelsize': 15,
            'ytick.labelsize': 15,
            'text.color': colors['text'],
            'savefig.dpi': 300,
            'savefig.bbox': 'tight',
            'savefig.facecolor': 'white'
        })
        
        return colors
    
    @staticmethod
    def get_model_colors(model_list: List[str]) -> List[str]:
        """Get the color mapping for each model."""
        colors = {
            'FFNN': "#E7C505",
            'SW_CNN': "#2DB1E1",
            'CW_CNN': "#6CDD8E",
            'CNN_LSTM': "#E17638",
            'CNN_tsaLSTM': "#B565DC",
            'MiniViT': "#CD424B",
        }

        color_list = [colors[model] for model in model_list if model in colors]

        return color_list

    @staticmethod
    def _add_plot_enhancements(ax, title, xlabel, ylabel, colors):
        """Add professional academic styling to plots."""
        # Title styling
        if title:
            ax.set_title(title, fontsize=20, fontweight='bold', pad=15, color=colors['text'])

        # Axis labels
        ax.set_xlabel(xlabel, fontsize=18, fontweight='normal', color=colors['text'])
        ax.set_ylabel(ylabel, fontsize=18, fontweight='normal', color=colors['text'])

        # Grid styling
        ax.grid(True, alpha=0.4, linestyle='-', linewidth=0.8, color=colors['grid'])
        ax.set_axisbelow(True)
        
        # Clean spine styling
        for spine in ax.spines.values():
            spine.set_color(colors['text'])
            spine.set_linewidth(1.0)
        
        # Tick styling
        ax.tick_params(colors=colors['text'], which='both', width=1.0, direction='in')
        ax.tick_params(which='major', length=5)
        ax.tick_params(which='minor', length=3)
        
        # Clean background
        ax.set_facecolor(colors['background'])


    @staticmethod
    def map_model_id(model_id: str) -> str:

        return PlotUtils.model_mapping.get(model_id, model_id)
    
    @staticmethod
    def format_save_path(path: str, model_id: str, plot_directory: str, plot_name: str, exp: int, sub_exp: int, file_extension: str = 'pdf') -> str:
        """Format the save path for plots with model ID, experiment, and sub-experiment."""
        """Saves pdf for better quality in LaTeX documents. eps does not support transparency, which is needed for the legend."""

        formatted_path = os.path.join(path, plot_directory, f"{model_id}-exp{exp}.{sub_exp}-{plot_name}.{file_extension}")

        if not os.path.exists(os.path.dirname(formatted_path)):
            os.makedirs(os.path.dirname(formatted_path))

        return formatted_path