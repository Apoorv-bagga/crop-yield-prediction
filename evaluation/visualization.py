"""
Visualization Module.

Generates all plots required for the paper and analysis:
- Actual vs Predicted scatter plots
- Convergence curves for optimization algorithms
- Feature importance bar charts
- Residual diagnostic plots
- Model comparison bar charts
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import seaborn as sns
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import FIGURES_DIR

# Set publication-quality plot style
plt.rcParams.update({
    'font.family': 'serif',
    'font.size': 10,
    'axes.labelsize': 11,
    'axes.titlesize': 12,
    'xtick.labelsize': 9,
    'ytick.labelsize': 9,
    'legend.fontsize': 9,
    'figure.dpi': 150,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
})


def plot_actual_vs_predicted(y_true, y_pred, model_name="Model", save=True):
    """Create actual vs predicted scatter plot with regression line."""
    fig, ax = plt.subplots(1, 1, figsize=(6, 5))
    
    ax.scatter(y_true, y_pred, alpha=0.5, s=20, c='steelblue', edgecolors='none')
    
    # Perfect prediction line
    min_val = min(y_true.min(), y_pred.min())
    max_val = max(y_true.max(), y_pred.max())
    ax.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=1.5, label='Perfect Prediction')
    
    # Regression line
    z = np.polyfit(y_true, y_pred, 1)
    p = np.poly1d(z)
    x_line = np.linspace(min_val, max_val, 100)
    ax.plot(x_line, p(x_line), 'g-', linewidth=1.5, alpha=0.7, label=f'Fit: y={z[0]:.2f}x+{z[1]:.1f}')
    
    from sklearn.metrics import r2_score
    r2 = r2_score(y_true, y_pred)
    ax.set_xlabel('Actual Yield (kg/ha)')
    ax.set_ylabel('Predicted Yield (kg/ha)')
    ax.set_title(f'{model_name}\nActual vs Predicted (R² = {r2:.4f})')
    ax.legend(loc='upper left')
    ax.grid(True, alpha=0.3)
    
    if save:
        path = os.path.join(FIGURES_DIR, f"actual_vs_pred_{model_name.replace(' ', '_')}.png")
        fig.savefig(path)
        plt.close(fig)
        return path
    return fig


def plot_convergence_curves(convergence_dict, save=True):
    """Plot convergence curves for multiple optimizers."""
    fig, ax = plt.subplots(1, 1, figsize=(8, 5))
    
    colors = plt.cm.Set2(np.linspace(0, 1, len(convergence_dict)))
    
    for (name, curve), color in zip(convergence_dict.items(), colors):
        ax.plot(curve, label=name, linewidth=1.5, color=color)
    
    ax.set_xlabel('Iteration / Trial')
    ax.set_ylabel('Best MSE (Fitness)')
    ax.set_title('Optimizer Convergence Comparison')
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_yscale('log')
    
    if save:
        path = os.path.join(FIGURES_DIR, "convergence_curves.png")
        fig.savefig(path)
        plt.close(fig)
        return path
    return fig


def plot_feature_importance(feature_names, importance_scores, method_name="SHAP", top_n=15, save=True):
    """Plot feature importance bar chart."""
    # Sort by importance
    sorted_idx = np.argsort(importance_scores)[::-1][:top_n]
    
    fig, ax = plt.subplots(1, 1, figsize=(8, 6))
    
    names = [feature_names[i] for i in sorted_idx]
    scores = [importance_scores[i] for i in sorted_idx]
    
    bars = ax.barh(range(len(names)), scores[::-1], color='steelblue', edgecolor='navy', alpha=0.8)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names[::-1], fontsize=8)
    ax.set_xlabel('Importance Score')
    ax.set_title(f'Feature Importance ({method_name}) — Top {top_n}')
    ax.grid(True, axis='x', alpha=0.3)
    
    if save:
        path = os.path.join(FIGURES_DIR, f"feature_importance_{method_name}.png")
        fig.savefig(path)
        plt.close(fig)
        return path
    return fig


def plot_residual_diagnostics(y_true, y_pred, model_name="Model", save=True):
    """
    Create diagnostic residual plots (4-panel) as in paper's Fig. 12.
    a) Scale vs Location, b) Residuals vs Leverage, 
    c) Residuals vs Fitted, d) Normal Q-Q
    """
    residuals = y_true - y_pred
    standardized_residuals = (residuals - residuals.mean()) / residuals.std()
    
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    fig.suptitle(f'Diagnostic Residual Plots — {model_name}', fontsize=13)
    
    # (a) Residuals vs Fitted
    axes[0, 0].scatter(y_pred, residuals, alpha=0.5, s=15, c='steelblue')
    axes[0, 0].axhline(y=0, color='red', linestyle='--', linewidth=1)
    axes[0, 0].set_xlabel('Fitted Values')
    axes[0, 0].set_ylabel('Residuals')
    axes[0, 0].set_title('(a) Residuals vs Fitted')
    axes[0, 0].grid(True, alpha=0.3)
    
    # (b) Normal Q-Q plot
    from scipy import stats
    stats.probplot(standardized_residuals, dist="norm", plot=axes[0, 1])
    axes[0, 1].set_title('(b) Normal Q-Q Plot')
    axes[0, 1].grid(True, alpha=0.3)
    
    # (c) Scale-Location plot
    sqrt_abs_resid = np.sqrt(np.abs(standardized_residuals))
    axes[1, 0].scatter(y_pred, sqrt_abs_resid, alpha=0.5, s=15, c='steelblue')
    axes[1, 0].set_xlabel('Fitted Values')
    axes[1, 0].set_ylabel('√|Standardized Residuals|')
    axes[1, 0].set_title('(c) Scale-Location')
    axes[1, 0].grid(True, alpha=0.3)
    
    # (d) Residual histogram
    axes[1, 1].hist(residuals, bins=30, color='steelblue', edgecolor='navy', alpha=0.7, density=True)
    # Overlay normal curve
    x = np.linspace(residuals.min(), residuals.max(), 100)
    axes[1, 1].plot(x, stats.norm.pdf(x, residuals.mean(), residuals.std()), 
                    'r-', linewidth=1.5, label='Normal fit')
    axes[1, 1].set_xlabel('Residuals')
    axes[1, 1].set_ylabel('Density')
    axes[1, 1].set_title('(d) Residual Distribution')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save:
        path = os.path.join(FIGURES_DIR, f"residual_diagnostics_{model_name.replace(' ', '_')}.png")
        fig.savefig(path)
        plt.close(fig)
        return path
    return fig


def plot_model_comparison(results_df, metric="R2", save=True):
    """Plot bar chart comparing models on a specific metric."""
    fig, ax = plt.subplots(1, 1, figsize=(10, 5))
    
    models = results_df.index.tolist()
    values = results_df[metric].values
    
    colors = plt.cm.viridis(np.linspace(0.2, 0.8, len(models)))
    bars = ax.bar(range(len(models)), values, color=colors, edgecolor='black', alpha=0.85)
    
    ax.set_xticks(range(len(models)))
    ax.set_xticklabels(models, rotation=45, ha='right', fontsize=8)
    ax.set_ylabel(metric)
    ax.set_title(f'Model Comparison — {metric}')
    ax.grid(True, axis='y', alpha=0.3)
    
    # Add value labels on bars
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f'{val:.3f}', ha='center', va='bottom', fontsize=7)
    
    plt.tight_layout()
    
    if save:
        path = os.path.join(FIGURES_DIR, f"model_comparison_{metric}.png")
        fig.savefig(path)
        plt.close(fig)
        return path
    return fig
