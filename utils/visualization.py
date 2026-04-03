import numpy as np
import matplotlib.pyplot as plt
from typing import Dict, List, Optional
import os


class Visualizer:
    """
    Results visualization class
    
    Used for plotting convergence curves, performance comparisons, and other visualization results for optimization algorithms.
    """
    
    def __init__(self, save_dir: str = 'results'):
        """
        Initialize the visualizer
        
        Parameters:
            save_dir: Directory to save images
        """

        self.save_dir = save_dir
        if not os.path.exists(save_dir):
            os.makedirs(save_dir)
        
        plt.rcParams['font.sans-serif'] = ['Arial']
        plt.rcParams['axes.unicode_minus'] = False
    
    def plot_convergence(self, histories: Dict[str, List[float]], title: str = "Convergence Curves", 
                        save_name: Optional[str] = None):
        """
        Plot convergence curve comparison
        
        Parameters:
            histories: Algorithm history dictionary
            title: Chart title
            save_name: Save file name
        """

        plt.figure(figsize=(10, 6))
        
        colors = ['b', 'r', 'g', 'm', 'c', 'y']
        markers = ['o', 's', '^', 'd', 'v', '*']
        
        all_values = []
        for history in histories.values():
            all_values.extend(history)
        all_values = np.array(all_values)
        has_negative = np.any(all_values < 0)
        
        for idx, (name, history) in enumerate(histories.items()):
            iterations = np.arange(len(history))
            color = colors[idx % len(colors)]
            marker = markers[idx % len(markers)]
            
            if has_negative:
                plt.plot(iterations, history, label=name, color=color, 
                        marker=marker, markevery=max(1, len(history)//10), linewidth=2)
            else:
                plt.semilogy(iterations, history, label=name, color=color, 
                        marker=marker, markevery=max(1, len(history)//10), linewidth=2)
        
        plt.xlabel('Iteration', fontsize=12)
        if has_negative:
            plt.ylabel('Objective Function Value', fontsize=12)
        else:
            plt.ylabel('Objective Function Value (Log Scale)', fontsize=12)
        plt.title(title, fontsize=14, fontweight='bold')
        plt.legend(fontsize=10)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        if save_name:
            save_path = os.path.join(self.save_dir, save_name)
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"图表已保存至: {save_path}")
        
        plt.show()
    
    def plot_performance_comparison(self, results: Dict[str, Dict], metric: str = 'best_fitness',
                                   title: str = "Performance Comparison", save_name: Optional[str] = None):
        """
        Plot performance comparison bar chart
        
        Parameters:
            results: Results dictionary
            metric: Comparison metric
            title: Chart title
            save_name: Save file name
        """

        plt.figure(figsize=(10, 6))
        
        algorithms = list(results.keys())
        values = [results[alg][metric] for alg in algorithms]
        
        colors = ['skyblue', 'lightcoral', 'lightgreen', 'plum', 'lightcyan']
        bars = plt.bar(algorithms, values, color=colors, alpha=0.8, edgecolor='black', linewidth=1.5)
        
        for bar in bars:
            height = bar.get_height()
            plt.text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.4f}',
                    ha='center', va='bottom', fontsize=10, fontweight='bold')
        
        plt.xlabel('Algorithm', fontsize=12)
        plt.ylabel(metric, fontsize=12)
        plt.title(title, fontsize=14, fontweight='bold')
        plt.grid(True, alpha=0.3, axis='y')
        plt.tight_layout()
        
        if save_name:
            save_path = os.path.join(self.save_dir, save_name)
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"图表已保存至: {save_path}")
        
        plt.show()
    
    def plot_time_comparison(self, results: Dict[str, Dict], title: str = "Computation Time Comparison",
                            save_name: Optional[str] = None):
        """
        Plot computation time comparison chart
        
        Parameters:
            results: Results dictionary
            title: Chart title
            save_name: Save file name
        """

        plt.figure(figsize=(10, 6))
        
        algorithms = list(results.keys())
        times = [results[alg]['time'] for alg in algorithms]
        
        colors = ['skyblue', 'lightcoral', 'lightgreen', 'plum', 'lightcyan']
        bars = plt.bar(algorithms, times, color=colors, alpha=0.8, edgecolor='black', linewidth=1.5)
        
        for bar in bars:
            height = bar.get_height()
            plt.text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.2f}s',
                    ha='center', va='bottom', fontsize=10, fontweight='bold')
        
        plt.xlabel('Algorithm', fontsize=12)
        plt.ylabel('Computation Time (seconds)', fontsize=12)
        plt.title(title, fontsize=14, fontweight='bold')
        plt.grid(True, alpha=0.3, axis='y')
        plt.tight_layout()
        
        if save_name:
            save_path = os.path.join(self.save_dir, save_name)
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"图表已保存至: {save_path}")
        
        plt.show()
    
    def plot_boxplot_comparison(self, results_dict: Dict[str, List[float]], title: str = "Multiple Run Results Comparison",
                                save_name: Optional[str] = None):
        """
        Plot boxplot comparison for multiple runs
        
        Parameters:
            results_dict: Multiple run results dictionary
            title: Chart title
            save_name: Save file name
        """

        plt.figure(figsize=(10, 6))
        
        algorithms = list(results_dict.keys())
        data = [results_dict[alg] for alg in algorithms]
        
        bp = plt.boxplot(data, labels=algorithms, patch_artist=True, widths=0.6)
        
        colors = ['skyblue', 'lightcoral', 'lightgreen', 'plum', 'lightcyan']
        for patch, color in zip(bp['boxes'], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)
            patch.set_edgecolor('black')
        
        plt.xlabel('Algorithm', fontsize=12)
        plt.ylabel('Objective Function Value', fontsize=12)
        plt.title(title, fontsize=14, fontweight='bold')
        plt.grid(True, alpha=0.3, axis='y')
        plt.tight_layout()
        
        if save_name:
            save_path = os.path.join(self.save_dir, save_name)
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"图表已保存至: {save_path}")
        
        plt.show()
