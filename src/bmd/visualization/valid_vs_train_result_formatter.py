import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from scipy import stats
import warnings
import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from ..utils.io import load_jsonl
from ..utils.utils import resolve_experiments_path
from .plot_utils import PlotUtils


class ValidVsTrainExperimentAnalysis:

    def __init__(self, exp, sub_exp, model_list=None, save_path:str = ""):
        self.exp = exp
        self.sub_exp = sub_exp
        self.model_list = model_list if model_list is not None else []
        self.fig_size = (8, 8)
        self.save_path = save_path

    def convert_to_dataframe(self, complete_results):
        # Convert results to DataFrame for easier analysis
        data_rows = []
        for model_id, simulations in complete_results.items():
            for sim_num, results in simulations.items():
                row = {'model': model_id, 'simulation': sim_num}
                row.update(results)
                data_rows.append(row)
        
        df = pd.DataFrame(data_rows)

        return df

    def summary_statistics(self, df, path: str="", verbose: bool=False):
        metrics = ['best_model_val_accuracy', 'best_model_train_accuracy', 
                'best_model_val_loss', 'best_model_train_loss',
                'last_model_val_accuracy', 'last_model_train_accuracy']

        stats = df.groupby('model')[metrics].agg(['mean', 'std', 'min', 'max']).round(4)

        if path:
            filename = PlotUtils.format_save_path(
                path=path,
                model_id='all',
                plot_directory="training_result_all",
                plot_name="summary_statistics",
                exp=self.exp,
                sub_exp=self.sub_exp,
                file_extension="csv"
            )
            stats.to_csv(filename)

        return stats

    def plot_model_comparison(self, df, path: str="", verbose: bool=False):
        """Create individual model performance comparison plots."""
        
        # Add derived metrics if not already present
        if 'accuracy_gap' not in df.columns:
            df['accuracy_gap'] = df['best_model_train_accuracy'] - df['best_model_val_accuracy']
        if 'loss_gap' not in df.columns:
            df['loss_gap'] = df['best_model_val_loss'] - df['best_model_train_loss']
        
        colors = PlotUtils.get_model_colors(self.model_list)
        df['model'] = df['model'].map(lambda x: PlotUtils.model_mapping.get(x, x))
        model_list_mapped = [PlotUtils.model_mapping.get(m, m) for m in self.model_list]
        ###############################################################################
        # 1. Best Model Validation Accuracy
        ###############################################################################
        plt.figure(figsize=self.fig_size)
        ax = sns.boxplot(
            data=df,
            x='model',
            y='best_model_val_accuracy',
            order=model_list_mapped,
            hue="model",          # map colors by the x variable
            palette=colors,       # list (aligned with `order`) or dict {category: color}
            dodge=False,          # keep one box per x category
            legend=False          # no redundant legend for hue==x
        )
        PlotUtils._add_plot_enhancements(
            ax=ax,
            # title=f'Best Model Validation Accuracy',
            title=None,
            xlabel='',
            ylabel='Validation Accuracy',
            colors=PlotUtils._configure_plot_style()
        )
        plt.xticks(rotation=45)
        plt.tight_layout()
        
        if path:
            filename = PlotUtils.format_save_path(
                path=path,
                model_id='all',
                plot_directory="training_result_all",
                plot_name="best_model_validation_accuracy",
                exp=self.exp,
                sub_exp=self.sub_exp
            )
            plt.savefig(filename, dpi=300, bbox_inches='tight', facecolor='white', edgecolor='none')
        if verbose:
            plt.show()
        else:
            plt.close()

        ###############################################################################
        # 2. Best Model Training Accuracy
        ###############################################################################
        plt.figure(figsize=self.fig_size)
        ax = sns.boxplot(
            data=df,
            x="model",
            y="best_model_train_accuracy",
            order=model_list_mapped,
            hue="model",          # map colors by the x variable
            palette=colors,       # list (aligned with `order`) or dict {category: color}
            dodge=False,          # keep one box per x category
            legend=False          # no redundant legend for hue==x
        )
        PlotUtils._add_plot_enhancements(
            ax=ax,
            # title=f'Best Model Training Accuracy',
            title=None,
            xlabel='',
            ylabel='Training Accuracy',
            colors=PlotUtils._configure_plot_style()
        )

        plt.xticks(rotation=45)
        plt.tight_layout()
        if path:
            filename = PlotUtils.format_save_path(
                path=path,
                model_id='all',
                plot_directory="training_result_all",
                plot_name="best_model_training_accuracy",
                exp=self.exp,
                sub_exp=self.sub_exp
            )
            plt.savefig(filename, dpi=300, bbox_inches='tight', facecolor='white', edgecolor='none')
        if verbose:
            plt.show()
        else:
            plt.close()
        
        ###############################################################################
        # 5. Overfitting Analysis (Accuracy Gap)
        ###############################################################################
        fig, ax = plt.subplots(figsize=self.fig_size)
        _style_colors = PlotUtils._configure_plot_style()
        sns.boxplot(
            data=df,
            x='model',
            y='accuracy_gap',
            order=model_list_mapped,
            hue="model",
            palette=colors,
            dodge=False,
            legend=False,
            linewidth=1.2,
            fliersize=0,          # hide default outlier markers; strip plot covers them
            ax=ax,
        )
        sns.stripplot(
            data=df,
            x='model',
            y='accuracy_gap',
            order=model_list_mapped,
            hue="model",
            palette=colors,
            dodge=False,
            legend=False,
            size=5,
            alpha=0.55,
            jitter=True,
            ax=ax,
        )
        # Shade the "underfitting" region (gap < 0) subtly
        ax.axhspan(ax.get_ylim()[0] if ax.get_ylim()[0] < 0 else -0.01,
                   0, color=_style_colors['main'], alpha=0.05, zorder=0)
        ax.axhline(y=0, color=_style_colors['accent'], linestyle='--',
                   linewidth=1.4, alpha=0.85, label='No Gap (Train = Val)')
        ax.legend(fontsize=11, framealpha=0.85)
        PlotUtils._add_plot_enhancements(
            ax=ax,
            # title=f'Overfitting Analysis (Train-Val Accuracy Gap)',
            title=None,
            xlabel='',
            ylabel='Accuracy Gap (Train − Val)',
            colors=_style_colors,
        )
        plt.xticks(rotation=45)
        plt.tight_layout()
        if path:
            filename = PlotUtils.format_save_path(
                path=path,
                model_id='all',
                plot_directory="training_result_all",
                plot_name="overfitting_analysis",
                exp=self.exp,
                sub_exp=self.sub_exp
            )
            plt.savefig(filename, dpi=300, bbox_inches='tight', facecolor='white', edgecolor='none')

        if verbose:
            plt.show()
        else:
            plt.close()
        
        return df

    def perform_statistical_analysis(self, df):
        """Perform ANOVA and pairwise comparisons."""

        model_groups = [group['best_model_val_accuracy'].values for name, group in df.groupby('model')]
        f_stat, p_value = stats.f_oneway(*model_groups)

        return f_stat, p_value

    def calculate_model_rankings(self, df):
        """Calculate and display model rankings."""

        ranking_metrics = {
            'Val_Accuracy_Mean': df.groupby('model')['best_model_val_accuracy'].mean(),
            'Val_Accuracy_Std': df.groupby('model')['best_model_val_accuracy'].std(),
            'Train_Accuracy_Mean': df.groupby('model')['best_model_train_accuracy'].mean(),
            'Overfitting_Score': df.groupby('model')['accuracy_gap'].mean(),
            'Val_Loss_Mean': df.groupby('model')['best_model_val_loss'].mean()
        }
        
        ranking_df = pd.DataFrame(ranking_metrics).round(4)
        ranking_df['Overall_Rank'] = ranking_df['Val_Accuracy_Mean'].rank(ascending=False)
        ranking_df = ranking_df.sort_values('Overall_Rank')
        

        return ranking_df

    def analyze_model_consistency(self, df):
        """Analyze model consistency across simulations."""
        
        consistency_metrics = {
            'CV_Val_Accuracy': df.groupby('model')['best_model_val_accuracy'].apply(lambda x: x.std() / x.mean()),
            'Range_Val_Accuracy': df.groupby('model')['best_model_val_accuracy'].apply(lambda x: x.max() - x.min()),
            'Reliability_Score': df.groupby('model')['best_model_val_accuracy'].apply(lambda x: x.mean() - x.std())
        }
        
        consistency_df = pd.DataFrame(consistency_metrics).round(4)
        consistency_df = consistency_df.sort_values('Reliability_Score', ascending=False)
        
        return consistency_df

    def plot_performance_distributions(self, df, path: str="", verbose: bool=False):
        """Create individual performance distribution plots."""
        
        colors = PlotUtils.get_model_colors(self.model_list)

        # Add derived metrics if not already present
        if 'accuracy_gap' not in df.columns:
            df['accuracy_gap'] = df['best_model_train_accuracy'] - df['best_model_val_accuracy']
        
        # 3. Simulation Performance Heatmap
        plt.figure(figsize=self.fig_size)
        
        pivot_data = df.pivot(index='simulation', columns='model', values='best_model_val_accuracy')
        
        # Calculate averages
        model_averages = pivot_data.mean(axis=0)
        simulation_averages = pivot_data.mean(axis=1)
        
        # Create extended data with averages
        pivot_extended = pivot_data.copy()
        pivot_extended.loc['Avg'] = model_averages
        
        # Add average column
        avg_col = simulation_averages.tolist() + [pivot_data.values.mean()]
        pivot_extended['Avg'] = avg_col
        
        # Print summary statistics
        print("\n" + "="*60)
        print("SIMULATION PERFORMANCE SUMMARY")
        print("="*60)
        print(f"Overall Average Validation Accuracy: {pivot_data.values.mean():.4f}")
        print(f"Best Model (by average): {model_averages.idxmax()} ({model_averages.max():.4f})")
        print(f"Worst Model (by average): {model_averages.idxmin()} ({model_averages.min():.4f})")
        print(f"Best Simulation: {simulation_averages.idxmax()} ({simulation_averages.max():.4f})")
        print(f"Worst Simulation: {simulation_averages.idxmin()} ({simulation_averages.min():.4f})")
        print(f"Model Performance Range: {model_averages.max() - model_averages.min():.4f}")
        print(f"Simulation Performance Range: {simulation_averages.max() - simulation_averages.min():.4f}")
        
        # 4. Training Efficiency / Best Model Epoch
        fig, ax = plt.subplots(figsize=self.fig_size)
        df['model'] = df['model'].map(lambda x: PlotUtils.model_mapping.get(x, x))
        model_list_mapped = [PlotUtils.model_mapping.get(m, m) for m in self.model_list]
        _style_colors = PlotUtils._configure_plot_style()

        sns.boxplot(
            data=df,
            x='model',
            y='best_model_epoch',
            order=model_list_mapped,
            hue="model",
            palette=colors,
            dodge=False,
            legend=False,
            linewidth=1.2,
            fliersize=0,
            ax=ax,
        )
        sns.stripplot(
            data=df,
            x='model',
            y='best_model_epoch',
            order=model_list_mapped,
            hue="model",
            palette=colors,
            dodge=False,
            legend=False,
            size=5,
            alpha=0.55,
            jitter=True,
            ax=ax,
        )
        # Overlay mean markers so early-stopping convergence epoch is clearly visible
        means = df.groupby('model', sort=False)['best_model_epoch'].mean()
        for i, model_name in enumerate(model_list_mapped):
            if model_name in means.index:
                ax.plot(i, means[model_name], marker='D', color='white',
                        markeredgecolor=_style_colors['text'], markeredgewidth=1.2,
                        markersize=7, zorder=5, label='Mean' if i == 0 else '_nolegend_')
        ax.legend(fontsize=11, framealpha=0.85)
        PlotUtils._add_plot_enhancements(
            ax=ax,
            # title=f'Training Efficiency (Best Model Epoch)',
            title=None,
            xlabel='',
            ylabel='Best Checkpoint Epoch',
            colors=_style_colors,
        )
        plt.xticks(rotation=45)
        plt.tight_layout()
        
        if path:
            filename = PlotUtils.format_save_path(
                path=path,
                model_id='all',
                plot_directory="training_result_all",
                plot_name="training_efficiency",
                exp=self.exp,
                sub_exp=self.sub_exp
            )
            plt.savefig(filename, dpi=300, bbox_inches='tight', facecolor='white', edgecolor='none')

        if verbose:
            plt.show()
        else:
            plt.close()

        # sns.barplot(
        #     data=df,
        #     x='model',
        #     y='best_model_val_accuracy',
        #     order=self.model_list,
        #     hue="model",          # map colors by the x variable
        #     palette=colors,       # list (aligned with `order`) or dict {category: color}
        #     dodge=False,          # keep one box per x category
        #     legend=False          # no redundant legend for hue==x
        # )
        # PlotUtils._add_plot_enhancements(
        #     ax=ax,
        #     # title=f'Average Validation Accuracy by Model',
        #     title=None,
        #     xlabel='Model',
        #     ylabel='Validation Accuracy',
        #     colors=PlotUtils._configure_plot_style()
        # )        
        # plt.xticks(rotation=45)
        # plt.tight_layout()
        
        # if path:
        #     filename = PlotUtils.format_save_path(
        #         path=path,
        #         model_id='all',
        #         plot_directory="training_result_all",
        #         plot_name="average_validation_accuracy_by_model",
        #         exp=self.exp,
        #         sub_exp=self.sub_exp
        #     )
        #     plt.savefig(filename, dpi=300, bbox_inches='tight', facecolor='white', edgecolor='none')

        # if verbose:
        #     plt.show()
        # else:
        #     plt.close()

    def analyze_experiment_results(self, complete_results, save: bool=False, verbose: bool=True):
        """
        Generate comprehensive visualizations and statistical metrics for experiment results
        
        Args:
            complete_results: Dictionary containing experiment results
            save_path: Path to save results (if None, results won't be saved)
            save_plots: Whether to save plot figures
            save_data: Whether to save statistical data and reports
        """
        if save:
            path = self.save_path
        else:
            path = None

        df = self.convert_to_dataframe(complete_results)    
        if df.empty:
            print("No data available for analysis")
            return

        plots_dir = None
        data_dir = None

        # # Create save directory structure if save_path is provided
        # if save_path:
        #     os.makedirs(save_path, exist_ok=True)
        #     plots_dir = os.path.join(save_path, 'plots')
        #     data_dir = os.path.join(save_path, 'data')
        #     if save_plots:
        #         os.makedirs(plots_dir, exist_ok=True)
        #     if save_data:
        #         os.makedirs(data_dir, exist_ok=True)
        

        df = self.plot_model_comparison(df, path=path, verbose=verbose)
        f_stat, p_value = self.perform_statistical_analysis(df)
        summary_stats = self.summary_statistics(df, path=path, verbose=verbose)
        ranking_df = self.calculate_model_rankings(df)
        consistency_df = self.analyze_model_consistency(df)
        
        if verbose:
            print("=== EXPERIMENT RESULTS ANALYSIS ===\n")
            
            # 1. Summary Statistics
            print("1. SUMMARY STATISTICS")
            print("=" * 50)    
            
            print(summary_stats)
            print("\n")
            
            # 2. Model Performance Comparison
            print("2. MODEL PERFORMANCE COMPARISON")
            print("=" * 50)

            # 3. Statistical Tests
            print("2. STATISTICAL ANALYSIS")
            print("=" * 50)
            

            print(f"ANOVA Test for Validation Accuracy:")
            print(f"F-statistic: {f_stat:.4f}")
            print(f"P-value: {p_value:.4f}")
            print(f"Significant difference between models: {'Yes' if p_value < 0.05 else 'No'}\n")
            
            # Pairwise comparisons (if significant)
            if p_value < 0.05:
                print("Pairwise Model Comparisons (Validation Accuracy):")
                models = df['model'].unique()
                for i, model1 in enumerate(models):
                    for model2 in models[i+1:]:
                        group1 = df[df['model'] == model1]['best_model_val_accuracy']
                        group2 = df[df['model'] == model2]['best_model_val_accuracy']
                        t_stat, p_val = stats.ttest_ind(group1, group2)
                        print(f"{model1} vs {model2}: t={t_stat:.3f}, p={p_val:.4f}")
                print()

        
            # 4. Model Ranking
            print("3. MODEL RANKING")
            print("=" * 50)
            print(ranking_df)
            print()
            
            # 5. Consistency Analysis
            print("4. MODEL CONSISTENCY ANALYSIS")
            print("=" * 50)
            print("Coefficient of Variation (lower is better):")
            print(consistency_df['CV_Val_Accuracy'].sort_values())
            print(f"\nRange of Performance (lower is better):")
            print(consistency_df['Range_Val_Accuracy'].sort_values())
            print(f"\nReliability Score (higher is better):")
            print(consistency_df['Reliability_Score'].sort_values(ascending=False))
            print()

        self.plot_performance_distributions(df, path=path, verbose=verbose)


        # Save data and generate report if path is provided
        if path:
            # Save raw results DataFrame
            filename = PlotUtils.format_save_path(
                path=path,
                model_id='all',
                plot_directory="training_result_all",
                plot_name="raw_results",
                exp=self.exp,
                sub_exp=self.sub_exp,
                file_extension="csv"
            )
            df.to_csv(filename, index=False)
            
            # Save summary statistics
            filename = PlotUtils.format_save_path(
                path=path,
                model_id='all',
                plot_directory="training_result_all",
                plot_name="summary_statistics",
                exp=self.exp,
                sub_exp=self.sub_exp,
                file_extension="csv"
            )
            summary_stats.to_csv(filename, index=False)

            # Save model rankings
            filename = PlotUtils.format_save_path(
                path=path,
                model_id='all',
                plot_directory="training_result_all",
                plot_name="model_rankings",
                exp=self.exp,
                sub_exp=self.sub_exp,
                file_extension="csv"
            )
            ranking_df.to_csv(filename, index=False)

            # Save consistency analysis
            filename = PlotUtils.format_save_path(
                path=path,
                model_id='all',
                plot_directory="training_result_all",
                plot_name="consistency_analysis",
                exp=self.exp,
                sub_exp=self.sub_exp,
                file_extension="csv"
            )
            consistency_df.to_csv(filename, index=False)

            # Generate and save comprehensive text report
            report_path = PlotUtils.format_save_path(
                path=path,
                model_id='all',
                plot_directory="training_result_all",
                plot_name="analysis_report",
                exp=self.exp,
                sub_exp=self.sub_exp,
                file_extension="txt"
            )

            with open(report_path, 'w') as f:
                f.write("=== EXPERIMENT RESULTS ANALYSIS REPORT ===\n\n")
                f.write("Generated on: {}\n\n".format(pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')))
                
                f.write("1. SUMMARY STATISTICS\n")
                f.write("=" * 50 + "\n")
                f.write(str(summary_stats) + "\n\n")
                
                f.write("2. STATISTICAL ANALYSIS\n")
                f.write("=" * 50 + "\n")
                f.write(f"ANOVA Test for Validation Accuracy:\n")
                f.write(f"F-statistic: {f_stat:.4f}\n")
                f.write(f"P-value: {p_value:.4f}\n")
                f.write(f"Significant difference between models: {'Yes' if p_value < 0.05 else 'No'}\n\n")
                
                f.write("3. MODEL RANKING\n")
                f.write("=" * 50 + "\n")
                f.write(str(ranking_df) + "\n\n")
                
                f.write("4. MODEL CONSISTENCY ANALYSIS\n")
                f.write("=" * 50 + "\n")
                f.write("Coefficient of Variation (lower is better):\n")
                f.write(str(consistency_df['CV_Val_Accuracy'].sort_values()) + "\n\n")
                f.write("Range of Performance (lower is better):\n")
                f.write(str(consistency_df['Range_Val_Accuracy'].sort_values()) + "\n\n")
                f.write("Reliability Score (higher is better):\n")
                f.write(str(consistency_df['Reliability_Score'].sort_values(ascending=False)) + "\n\n")
                
                f.write("5. SIMULATION PERFORMANCE SUMMARY\n")
                f.write("=" * 60 + "\n")
                pivot_data = df.pivot(index='simulation', columns='model', values='best_model_val_accuracy')
                model_averages = pivot_data.mean(axis=0)
                simulation_averages = pivot_data.mean(axis=1)
                f.write(f"Overall Average Validation Accuracy: {pivot_data.values.mean():.4f}\n")
                f.write(f"Best Model (by average): {model_averages.idxmax()} ({model_averages.max():.4f})\n")
                f.write(f"Worst Model (by average): {model_averages.idxmin()} ({model_averages.min():.4f})\n")
                f.write(f"Best Simulation: {simulation_averages.idxmax()} ({simulation_averages.max():.4f})\n")
                f.write(f"Worst Simulation: {simulation_averages.idxmin()} ({simulation_averages.min():.4f})\n")
                f.write(f"Model Performance Range: {model_averages.max() - model_averages.min():.4f}\n")
                f.write(f"Simulation Performance Range: {simulation_averages.max() - simulation_averages.min():.4f}\n")


        return df, ranking_df, consistency_df

    def extract_best_and_last_metrics(self, result_data):
        """
        Extract best and last epoch metrics from simulation results.
        
        Args:
            result_data: List of epoch results from JSONL file
            
        Returns:
            dict: Summary metrics for best and last epochs
        """
        # Initialize metrics
        best_metrics = {
            'epoch': 0,
            'train_loss': 0.0,
            'val_loss': 0.0,
            'train_accuracy': 0.0,
            'val_accuracy': 0.0
        }
        
        last_metrics = {
            'epoch': 0,
            'train_loss': 0.0,
            'val_loss': 0.0,
            'train_accuracy': 0.0,
            'val_accuracy': 0.0
        }
        
        # Find best checkpoint metrics
        for result in result_data:
            if result.get('checkpoint', False):
                best_metrics = {
                    'epoch': result['epoch'],
                    'train_loss': result['average_train_loss'],
                    'val_loss': result['average_valid_loss'],
                    'train_accuracy': result['average_train_accuracy'],
                    'val_accuracy': result['average_valid_accuracy']
                }
        
        # Get last epoch metrics
        if result_data:
            last_result = result_data[-1]
            last_metrics = {
                'epoch': last_result['epoch'],
                'train_loss': last_result['average_train_loss'],
                'val_loss': last_result['average_valid_loss'],
                'train_accuracy': last_result['average_train_accuracy'],
                'val_accuracy': last_result['average_valid_accuracy']
            }
        
        return {
            'best_model_epoch': best_metrics['epoch'],
            'best_model_train_loss': best_metrics['train_loss'],
            'best_model_val_loss': best_metrics['val_loss'],
            'best_model_train_accuracy': best_metrics['train_accuracy'],
            'best_model_val_accuracy': best_metrics['val_accuracy'],
            'last_model_epoch': last_metrics['epoch'],
            'last_model_train_loss': last_metrics['train_loss'],
            'last_model_val_loss': last_metrics['val_loss'],
            'last_model_train_accuracy': last_metrics['train_accuracy'],
            'last_model_val_accuracy': last_metrics['val_accuracy']
        }

    def collect_experiment_data(self, sim_range=range(1, 10)):
        """
        Collect and summarize data from experiment results.
        
        Args:
            exp: Experiment number
            sub_exp: Sub-experiment number  
            model_list: List of model names
            sim_range: Range of simulation numbers to process
            
        Returns:
            dict: Nested dictionary with results for each model and simulation
        """
        complete_results = {}
        
        for model_id in self.model_list:
            complete_results[model_id] = {}
            
            for sim_num in sim_range:
                result_path = resolve_experiments_path(f"exp{self.exp}/exp{self.exp}-{self.sub_exp}/{model_id}/results/sim_{sim_num}/all_simulation_{sim_num}.jsonl")

                if not os.path.exists(result_path):
                    print(f"Result file {result_path} does not exist. Skipping simulation {sim_num} for model {model_id}.")
                    continue
                    
                result_data = load_jsonl(result_path)
                summary_results = self.extract_best_and_last_metrics(result_data)
                complete_results[model_id][sim_num] = summary_results
        
        return complete_results

    def main_analysis(self, save: bool = False, verbose: bool = False):
        """
        Main function to run the complete experiment analysis.
        
        Args:
            save: Whether to save plot figures
            verbose: Whether to print detailed analysis information
        """
        
        # Collect experiment data
        complete_results = self.collect_experiment_data()
        
        results_df, model_rankings, consistency_analysis = self.analyze_experiment_results(
            complete_results, 
            save=save,
            verbose=verbose
        )
        
        return results_df, model_rankings, consistency_analysis
