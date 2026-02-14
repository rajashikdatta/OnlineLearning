"""
Extended plotting functions for PATCH V2 features.
"""

from pathlib import Path
from typing import List, Dict, Optional

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from vaol.config import PlotConfig
from vaol.data.base import TimeSeriesDataset
from vaol.eval.protocol import RunResult
from vaol.eval.detector_metrics import compute_segment_losses, compute_recovery_times


def plot_segment_losses(
    results: List[RunResult],
    changepoints: List[int],
    output_dir: Path,
    config: Optional[PlotConfig] = None
) -> None:
    """
    Plot average loss per segment for each method.
    
    Args:
        results: List of run results
        changepoints: List of true changepoints
        output_dir: Output directory
        config: Plot configuration
    """
    if not results:
        return
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Compute segment losses for each method
    segment_data = {}
    for result in results:
        losses = result.logs_df['loss'].values
        seg_losses, segments = compute_segment_losses(losses, changepoints)
        segment_data[result.learner_name] = seg_losses
    
    # Create bar plot
    n_segments = len(segment_data[results[0].learner_name])
    x = np.arange(n_segments)
    width = 0.8 / len(results)
    
    for i, result in enumerate(results):
        offset = (i - len(results)/2 + 0.5) * width
        ax.bar(x + offset, segment_data[result.learner_name], width, 
               label=result.learner_name, alpha=0.8)
    
    ax.set_xlabel('Segment')
    ax.set_ylabel('Average Loss')
    ax.set_title('Per-Segment Loss Comparison')
    ax.set_xticks(x)
    ax.set_xticklabels([f'Seg {i+1}' for i in range(n_segments)])
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    if config is None or config.save_png:
        fig.savefig(output_dir / 'segment_losses.png', dpi=150, bbox_inches='tight')
    if config is None or config.save_pdf:
        fig.savefig(output_dir / 'segment_losses.pdf', bbox_inches='tight')
    
    plt.close(fig)


def create_segment_loss_table(
    results: List[RunResult],
    changepoints: List[int],
    output_dir: Path
) -> pd.DataFrame:
    """
    Create CSV table of segment losses.
    
    Args:
        results: List of run results
        changepoints: List of true changepoints
        output_dir: Output directory
        
    Returns:
        DataFrame with segment losses
    """
    segment_data = {}
    
    for result in results:
        losses = result.logs_df['loss'].values
        seg_losses, segments = compute_segment_losses(losses, changepoints)
        segment_data[result.learner_name] = seg_losses
    
    df = pd.DataFrame(segment_data)
    df.index = [f'Segment_{i+1}' for i in range(len(df))]
    df.index.name = 'Segment'
    
    # Save to CSV
    csv_path = output_dir / 'segment_loss_table.csv'
    df.to_csv(csv_path)
    print(f"  Segment loss table saved to {csv_path}")
    
    return df


def create_recovery_time_table(
    results: List[RunResult],
    changepoints: List[int],
    output_dir: Path
) -> pd.DataFrame:
    """
    Create CSV table of recovery times after each changepoint.
    
    Args:
        results: List of run results
        changepoints: List of true changepoints
        output_dir: Output directory
        
    Returns:
        DataFrame with recovery times
    """
    recovery_data = {}
    
    for result in results:
        losses = result.logs_df['loss'].values
        recovery_times = compute_recovery_times(losses, changepoints, 
                                                window_before=50, 
                                                threshold_factor=1.5)
        recovery_data[result.learner_name] = recovery_times
    
    # Convert to DataFrame
    df_data = []
    for cp in changepoints:
        row = {'changepoint': cp}
        for method_name, recovery_dict in recovery_data.items():
            row[method_name] = recovery_dict.get(cp, -1)
        df_data.append(row)
    
    df = pd.DataFrame(df_data)
    df.set_index('changepoint', inplace=True)
    
    # Save to CSV
    csv_path = output_dir / 'recovery_time_table.csv'
    df.to_csv(csv_path)
    print(f"  Recovery time table saved to {csv_path}")
    
    return df


def plot_rolling_loss_zoom(
    results: List[RunResult],
    changepoints: List[int],
    output_dir: Path,
    window: int = 200,
    config: Optional[PlotConfig] = None
) -> None:
    """
    Plot rolling average loss zoomed around each changepoint.
    
    Creates a multi-panel plot with one panel per changepoint.
    
    Args:
        results: List of run results
        changepoints: List of true changepoints
        output_dir: Output directory
        window: Window size around each changepoint
        config: Plot configuration
    """
    if not changepoints or not results:
        return
    
    n_cps = len(changepoints)
    n_cols = min(3, n_cps)
    n_rows = (n_cps + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5*n_cols, 4*n_rows))
    if n_cps == 1:
        axes = np.array([axes])
    axes = axes.flatten()
    
    for idx, cp in enumerate(changepoints):
        ax = axes[idx]
        
        # Define window around changepoint
        start = max(0, cp - window)
        end = min(results[0].logs_df['t'].max(), cp + window)
        
        # Plot rolling average loss for each method
        for result in results:
            logs_df = result.logs_df
            mask = (logs_df['t'] >= start) & (logs_df['t'] <= end)
            t_vals = logs_df.loc[mask, 't'].values
            loss_vals = logs_df.loc[mask, 'loss'].values
            
            # Compute rolling average
            roll_window = 20
            if len(loss_vals) > roll_window:
                rolling_loss = pd.Series(loss_vals).rolling(roll_window, center=True).mean()
                ax.plot(t_vals, rolling_loss, label=result.learner_name, alpha=0.8)
        
        # Mark changepoint
        ax.axvline(cp, color='red', linestyle='--', alpha=0.5, label='Changepoint')
        
        ax.set_xlabel('Time')
        ax.set_ylabel('Rolling Avg Loss')
        ax.set_title(f'Around Changepoint at t={cp}')
        ax.grid(True, alpha=0.3)
        if idx == 0:
            ax.legend(fontsize=8)
    
    # Hide unused subplots
    for idx in range(n_cps, len(axes)):
        axes[idx].axis('off')
    
    plt.tight_layout()
    
    if config is None or config.save_png:
        fig.savefig(output_dir / 'rolling_loss_zoom.png', dpi=150, bbox_inches='tight')
    if config is None or config.save_pdf:
        fig.savefig(output_dir / 'rolling_loss_zoom.pdf', bbox_inches='tight')
    
    plt.close(fig)


def create_v2_plots(
    results: List[RunResult],
    dataset: TimeSeriesDataset,
    output_dir: Path,
    config: Optional[PlotConfig] = None
) -> None:
    """
    Create all V2 plots (segment losses, recovery times, rolling zoom).
    
    Args:
        results: List of run results
        dataset: Dataset with metadata
        output_dir: Output directory
        config: Plot configuration
    """
    # Extract changepoints from dataset metadata
    changepoints = dataset.meta.get('changepoints', [])
    
    if not changepoints:
        print("  No changepoints found in metadata, skipping V2 plots")
        return
    
    print("  Creating segment loss plot...")
    plot_segment_losses(results, changepoints, output_dir, config)
    
    print("  Creating segment loss table...")
    create_segment_loss_table(results, changepoints, output_dir)
    
    print("  Creating recovery time table...")
    create_recovery_time_table(results, changepoints, output_dir)
    
    print("  Creating rolling loss zoom plots...")
    plot_rolling_loss_zoom(results, changepoints, output_dir, window=200, config=config)
    
    print("  All V2 plots created!")
