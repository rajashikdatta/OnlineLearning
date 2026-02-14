"""
Plot generation for VAOL experiments.
"""

from pathlib import Path
from typing import List, Optional

import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from vaol.config import PlotConfig
from vaol.data.base import TimeSeriesDataset
from vaol.eval.protocol import RunResult


# Publication-quality settings
PLOT_PARAMS = {
    'font.size': 12,
    'axes.labelsize': 14,
    'axes.titlesize': 14,
    'legend.fontsize': 11,
    'xtick.labelsize': 11,
    'ytick.labelsize': 11,
    'lines.linewidth': 1.5,
    'figure.dpi': 150,
}

# Color palette for methods
COLORS = {
    'OGD': '#1f77b4',
    'AdaGrad': '#ff7f0e',
    'RMSProp': '#2ca02c',
    'VA-OMD': '#d62728',
    'VA-OMD_residual': '#d62728',
    'VA-OMD_gradient': '#9467bd',
}


def get_color(name: str) -> str:
    """Get color for a method, with fallback."""
    for key in COLORS:
        if key.lower() in name.lower():
            return COLORS[key]
    # Fallback to a default cycle
    default_colors = plt.cm.tab10.colors
    return default_colors[hash(name) % len(default_colors)]


def setup_plot_style(config: Optional[PlotConfig] = None) -> None:
    """Set up matplotlib style for publication-quality plots."""
    plt.rcParams.update(PLOT_PARAMS)
    try:
        if config and config.style:
            plt.style.use(config.style)
    except Exception:
        # Fallback if style not available
        pass


def plot_cumulative_loss(
    results: List[RunResult],
    output_dir: Path,
    config: Optional[PlotConfig] = None
) -> None:
    """
    Plot cumulative loss vs time for all methods.
    
    Args:
        results: List of run results
        output_dir: Directory to save plots
        config: Plot configuration
    """
    setup_plot_style(config)
    figsize = config.figsize if config else (10, 6)
    
    fig, ax = plt.subplots(figsize=figsize)
    
    for result in results:
        losses = result.logs_df['loss'].values
        cum_loss = np.cumsum(losses)
        color = get_color(result.learner_name)
        ax.plot(cum_loss, label=result.learner_name, color=color)
    
    ax.set_xlabel('Time step $t$')
    ax.set_ylabel('Cumulative Loss')
    ax.set_title('Cumulative Loss Over Time')
    ax.legend(loc='upper left')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # Save
    if config is None or config.save_png:
        fig.savefig(output_dir / 'cumulative_loss.png', dpi=150, bbox_inches='tight')
    if config is None or config.save_pdf:
        fig.savefig(output_dir / 'cumulative_loss.pdf', bbox_inches='tight')
    
    plt.close(fig)


def plot_step_sizes(
    results: List[RunResult],
    output_dir: Path,
    config: Optional[PlotConfig] = None
) -> None:
    """
    Plot learning rate (eta) vs time.
    
    Args:
        results: List of run results
        output_dir: Directory to save plots
        config: Plot configuration
    """
    setup_plot_style(config)
    figsize = config.figsize if config else (10, 6)
    
    fig, ax = plt.subplots(figsize=figsize)
    
    for result in results:
        if 'eta' in result.logs_df.columns:
            eta = result.logs_df['eta'].values
            color = get_color(result.learner_name)
            ax.plot(eta, label=result.learner_name, color=color, alpha=0.8)
    
    ax.set_xlabel('Time step $t$')
    ax.set_ylabel('Learning Rate $\\eta_t$')
    ax.set_title('Learning Rate Evolution')
    ax.legend(loc='upper right')
    ax.grid(True, alpha=0.3)
    ax.set_yscale('log')
    
    plt.tight_layout()
    
    if config is None or config.save_png:
        fig.savefig(output_dir / 'step_sizes.png', dpi=150, bbox_inches='tight')
    if config is None or config.save_pdf:
        fig.savefig(output_dir / 'step_sizes.pdf', bbox_inches='tight')
    
    plt.close(fig)


def plot_volatility_signal(
    results: List[RunResult],
    dataset: TimeSeriesDataset,
    output_dir: Path,
    config: Optional[PlotConfig] = None
) -> None:
    """
    Plot volatility signal with drift markers.
    
    Args:
        results: List of run results
        dataset: Dataset (for changepoint info)
        output_dir: Directory to save plots
        config: Plot configuration
    """
    setup_plot_style(config)
    figsize = config.figsize if config else (10, 6)
    
    fig, axes = plt.subplots(2, 1, figsize=(figsize[0], figsize[1] * 1.2), sharex=True)
    
    # Plot 1: Volatility signal s_t
    ax1 = axes[0]
    for result in results:
        if 's' in result.logs_df.columns:
            s = result.logs_df['s'].values
            color = get_color(result.learner_name)
            ax1.plot(s, label=result.learner_name, color=color, alpha=0.8)
    
    ax1.set_ylabel('Volatility Signal $s_t$')
    ax1.set_title('Volatility Signal Over Time')
    ax1.legend(loc='upper right')
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Discounted volatility S_t
    ax2 = axes[1]
    for result in results:
        if 'S' in result.logs_df.columns:
            S = result.logs_df['S'].values
            color = get_color(result.learner_name)
            ax2.plot(S, label=result.learner_name, color=color, alpha=0.8)
    
    ax2.set_xlabel('Time step $t$')
    ax2.set_ylabel('Discounted Volatility $S_t$')
    ax2.legend(loc='upper left')
    ax2.grid(True, alpha=0.3)
    
    # Add drift markers if available
    if 'changepoints' in dataset.meta:
        changepoints = dataset.meta.get('changepoints_adjusted', dataset.meta['changepoints'])
        for cp in changepoints:
            if 0 <= cp < len(results[0].logs_df):
                ax1.axvline(x=cp, color='red', linestyle='--', alpha=0.5, label='Changepoint' if cp == changepoints[0] else '')
                ax2.axvline(x=cp, color='red', linestyle='--', alpha=0.5)
    
    plt.tight_layout()
    
    if config is None or config.save_png:
        fig.savefig(output_dir / 'volatility_signal.png', dpi=150, bbox_inches='tight')
    if config is None or config.save_pdf:
        fig.savefig(output_dir / 'volatility_signal.pdf', bbox_inches='tight')
    
    plt.close(fig)


def plot_regret_proxy(
    results: List[RunResult],
    output_dir: Path,
    config: Optional[PlotConfig] = None
) -> None:
    """
    Plot cumulative regret proxy vs time.
    
    Args:
        results: List of run results
        output_dir: Directory to save plots
        config: Plot configuration
    """
    setup_plot_style(config)
    figsize = config.figsize if config else (10, 6)
    
    fig, ax = plt.subplots(figsize=figsize)
    
    for result in results:
        if 'cumulative_regret' in result.logs_df.columns:
            cum_regret = result.logs_df['cumulative_regret'].values
            color = get_color(result.learner_name)
            ax.plot(cum_regret, label=result.learner_name, color=color)
    
    ax.set_xlabel('Time step $t$')
    ax.set_ylabel('Cumulative Regret Proxy')
    ax.set_title('Regret vs Rolling Oracle')
    ax.legend(loc='upper left')
    ax.grid(True, alpha=0.3)
    ax.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
    
    plt.tight_layout()
    
    if config is None or config.save_png:
        fig.savefig(output_dir / 'regret_proxy.png', dpi=150, bbox_inches='tight')
    if config is None or config.save_pdf:
        fig.savefig(output_dir / 'regret_proxy.pdf', bbox_inches='tight')
    
    plt.close(fig)


def plot_residual_histogram(
    results: List[RunResult],
    dataset: TimeSeriesDataset,
    output_dir: Path,
    config: Optional[PlotConfig] = None
) -> None:
    """
    Plot histogram of residuals, split by before/after drift.
    
    Args:
        results: List of run results
        dataset: Dataset
        output_dir: Directory to save plots
        config: Plot configuration
    """
    if 'changepoints' not in dataset.meta:
        return  # Skip if no changepoints
    
    setup_plot_style(config)
    
    changepoints = dataset.meta.get('changepoints_adjusted', dataset.meta['changepoints'])
    if not changepoints:
        return
    
    # Use first changepoint for split
    split_point = changepoints[0]
    
    n_learners = len(results)
    fig, axes = plt.subplots(1, n_learners, figsize=(4 * n_learners, 4))
    if n_learners == 1:
        axes = [axes]
    
    for ax, result in zip(axes, results):
        residuals = result.logs_df['residual'].values
        
        before = residuals[:split_point]
        after = residuals[split_point:]
        
        ax.hist(before, bins=30, alpha=0.5, label='Before drift', density=True)
        ax.hist(after, bins=30, alpha=0.5, label='After drift', density=True)
        ax.set_xlabel('Residual')
        ax.set_ylabel('Density')
        ax.set_title(result.learner_name)
        ax.legend()
    
    plt.tight_layout()
    
    if config is None or config.save_png:
        fig.savefig(output_dir / 'residual_histogram.png', dpi=150, bbox_inches='tight')
    if config is None or config.save_pdf:
        fig.savefig(output_dir / 'residual_histogram.pdf', bbox_inches='tight')
    
    plt.close(fig)


def plot_loss_over_time(
    results: List[RunResult],
    dataset: TimeSeriesDataset,
    output_dir: Path,
    window: int = 50,
    config: Optional[PlotConfig] = None
) -> None:
    """
    Plot rolling average loss over time with changepoints.
    
    Args:
        results: List of run results
        dataset: Dataset
        output_dir: Directory to save plots
        window: Rolling window size
        config: Plot configuration
    """
    setup_plot_style(config)
    figsize = config.figsize if config else (10, 6)
    
    fig, ax = plt.subplots(figsize=figsize)
    
    for result in results:
        losses = result.logs_df['loss'].values
        # Compute rolling mean
        rolling = pd.Series(losses).rolling(window=window, min_periods=1).mean()
        color = get_color(result.learner_name)
        ax.plot(rolling, label=result.learner_name, color=color, alpha=0.8)
    
    # Add changepoints
    if 'changepoints' in dataset.meta:
        changepoints = dataset.meta.get('changepoints_adjusted', dataset.meta['changepoints'])
        for i, cp in enumerate(changepoints):
            if 0 <= cp < len(results[0].logs_df):
                ax.axvline(x=cp, color='red', linestyle='--', alpha=0.5,
                          label='Changepoint' if i == 0 else '')
    
    ax.set_xlabel('Time step $t$')
    ax.set_ylabel(f'Rolling Average Loss (window={window})')
    ax.set_title('Loss Over Time')
    ax.legend(loc='upper right')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if config is None or config.save_png:
        fig.savefig(output_dir / 'rolling_loss.png', dpi=150, bbox_inches='tight')
    if config is None or config.save_pdf:
        fig.savefig(output_dir / 'rolling_loss.pdf', bbox_inches='tight')
    
    plt.close(fig)


def plot_detector_statistic(
    results: List[RunResult],
    dataset: TimeSeriesDataset,
    output_dir: Path,
    config: Optional[PlotConfig] = None
) -> None:
    """
    Plot detector internal statistic vs threshold for restart methods.
    
    Shows when detector fires by plotting the test statistic and threshold line.
    
    Args:
        results: List of run results
        dataset: Dataset
        output_dir: Output directory
        config: Plot configuration
    """
    # Filter for methods with restart (detector)
    restart_results = [r for r in results if 'restart' in r.learner_name.lower()]
    
    if not restart_results:
        return  # No restart methods to plot
    
    plt.rcParams.update(PLOT_PARAMS)
    n_methods = len(restart_results)
    fig, axes = plt.subplots(n_methods, 1, figsize=(12, 3*n_methods), sharex=True)
    
    if n_methods == 1:
        axes = [axes]
    
    # Get changepoints if available
    changepoints = dataset.meta.get('changepoints', [])
    
    for ax, result in zip(axes, restart_results):
        df = result.logs_df
        t = df['t'].values
        
        # Extract detector statistic and threshold
        if 'detector_statistic' in df.columns:
            statistic = df['detector_statistic'].values
            
            # Get threshold from detector config or logs
            threshold = None
            if 'detector_threshold' in result.summary:
                threshold = result.summary['detector_threshold']
            elif len(result.detector_events) > 0:
                # Try to infer threshold from when detections occurred
                # For now, use a placeholder
                threshold = df['detector_statistic'].max() * 0.8
            
            # Plot statistic
            ax.plot(t, statistic, label='Detector Statistic', color='navy', alpha=0.7, linewidth=1.2)
            
            # Plot threshold line
            if threshold is not None:
                ax.axhline(threshold, color='red', linestyle='--', linewidth=2, 
                          label=f'Threshold = {threshold:.2f}')
            
            # Mark detection events
            if len(result.detector_events) > 0:
                for det_t in result.detector_events:
                    if det_t < len(statistic):
                        ax.axvline(det_t, color='orange', linestyle=':', alpha=0.5, linewidth=1.5)
            
            # Mark true changepoints
            for cp in changepoints:
                ax.axvline(cp, color='green', linestyle='--', alpha=0.3, linewidth=1.5)
            
            ax.set_ylabel('Detector Statistic')
            ax.set_title(f'{result.learner_name}')
            ax.legend(loc='upper right')
            ax.grid(True, alpha=0.3)
        else:
            ax.text(0.5, 0.5, 'No detector statistic logged', 
                   ha='center', va='center', transform=ax.transAxes)
    
    axes[-1].set_xlabel('Time Step')
    fig.suptitle('Detector Internal Statistic vs Threshold', fontsize=16, y=0.995)
    plt.tight_layout(rect=[0, 0, 1, 0.99])
    
    if config is None or config.save_png:
        fig.savefig(output_dir / 'detector_statistic.png', dpi=150, bbox_inches='tight')
    if config is None or config.save_pdf:
        fig.savefig(output_dir / 'detector_statistic.pdf', bbox_inches='tight')
    
    plt.close(fig)


def create_all_plots(
    results: List[RunResult],
    dataset: TimeSeriesDataset,
    output_dir: Path,
    config: Optional[PlotConfig] = None
) -> None:
    """
    Create all experiment plots.
    
    Args:
        results: List of run results
        dataset: Dataset
        output_dir: Output directory
        config: Plot configuration
    """
    print("  Creating cumulative loss plot...")
    plot_cumulative_loss(results, output_dir, config)
    
    print("  Creating step sizes plot...")
    plot_step_sizes(results, output_dir, config)
    
    print("  Creating volatility signal plot...")
    plot_volatility_signal(results, dataset, output_dir, config)
    
    print("  Creating regret proxy plot...")
    plot_regret_proxy(results, output_dir, config)
    
    print("  Creating rolling loss plot...")
    plot_loss_over_time(results, dataset, output_dir, config=config)
    
    print("  Creating residual histogram...")
    plot_residual_histogram(results, dataset, output_dir, config)
    
    print("  Creating detector statistic plot...")
    plot_detector_statistic(results, dataset, output_dir, config)
    
    print("  All plots created!")
