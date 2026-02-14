"""
Evaluation metrics for online learning.
"""

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


def cumulative_loss(losses: np.ndarray) -> np.ndarray:
    """
    Compute cumulative loss over time.
    
    Args:
        losses: Array of per-step losses, shape (T,)
        
    Returns:
        Cumulative loss array, shape (T,)
    """
    return np.cumsum(losses)


def average_loss(losses: np.ndarray) -> float:
    """
    Compute average loss.
    
    Args:
        losses: Array of per-step losses
        
    Returns:
        Average loss value
    """
    return float(np.mean(losses))


def regret_proxy(
    algo_losses: np.ndarray,
    oracle_losses: np.ndarray
) -> Tuple[np.ndarray, float]:
    """
    Compute regret proxy: cumulative difference vs oracle.
    
    Args:
        algo_losses: Per-step losses of the algorithm
        oracle_losses: Per-step losses of the oracle comparator
        
    Returns:
        Tuple of (cumulative regret array, total regret)
    """
    diff = algo_losses - oracle_losses
    cum_regret = np.cumsum(diff)
    total_regret = float(cum_regret[-1]) if len(cum_regret) > 0 else 0.0
    return cum_regret, total_regret


def per_regime_loss(
    losses: np.ndarray,
    regime_ids: np.ndarray
) -> Dict[int, Dict[str, float]]:
    """
    Compute loss statistics per regime (for synthetic piecewise data).
    
    Args:
        losses: Per-step losses
        regime_ids: Regime ID for each time step
        
    Returns:
        Dict mapping regime_id -> {"mean": ..., "std": ..., "total": ...}
    """
    unique_regimes = np.unique(regime_ids)
    results = {}
    
    for regime in unique_regimes:
        mask = regime_ids == regime
        regime_losses = losses[mask]
        results[int(regime)] = {
            "mean": float(np.mean(regime_losses)),
            "std": float(np.std(regime_losses)),
            "total": float(np.sum(regime_losses)),
            "count": int(np.sum(mask))
        }
    
    return results


def compute_summary_metrics(
    logs_df: pd.DataFrame,
    oracle_losses: Optional[np.ndarray] = None,
    regime_ids: Optional[np.ndarray] = None,
    n_restarts: int = 0,
    runtime_sec: float = 0.0
) -> Dict[str, float]:
    """
    Compute summary metrics from experiment logs.
    
    Args:
        logs_df: DataFrame with columns including 'loss'
        oracle_losses: Optional oracle losses for regret computation
        regime_ids: Optional regime IDs for per-regime metrics
        n_restarts: Number of restarts (for restart-based methods)
        runtime_sec: Runtime in seconds
        
    Returns:
        Dict of summary metrics
    """
    losses = logs_df['loss'].values
    
    metrics = {
        'cumulative_loss': float(np.sum(losses)),
        'average_loss': float(np.mean(losses)),
        'loss_std': float(np.std(losses)),
        'n_restarts': n_restarts,
        'runtime_sec': runtime_sec,
    }
    
    if oracle_losses is not None:
        _, total_regret = regret_proxy(losses, oracle_losses)
        metrics['regret_proxy'] = total_regret
        metrics['avg_regret'] = total_regret / len(losses) if len(losses) > 0 else 0.0
    
    if regime_ids is not None and len(regime_ids) == len(losses):
        regime_metrics = per_regime_loss(losses, regime_ids)
        for regime, rm in regime_metrics.items():
            metrics[f'regime_{regime}_avg_loss'] = rm['mean']
    
    return metrics


def windowed_metrics(
    losses: np.ndarray,
    window_size: int = 100
) -> Dict[str, np.ndarray]:
    """
    Compute windowed/rolling metrics.
    
    Args:
        losses: Per-step losses
        window_size: Size of rolling window
        
    Returns:
        Dict with rolling mean and std
    """
    if len(losses) < window_size:
        return {
            'rolling_mean': losses,
            'rolling_std': np.zeros_like(losses)
        }
    
    # Compute rolling statistics using convolution
    kernel = np.ones(window_size) / window_size
    rolling_mean = np.convolve(losses, kernel, mode='valid')
    
    # For rolling std, need to compute manually
    rolling_std = np.array([
        np.std(losses[i:i+window_size]) 
        for i in range(len(losses) - window_size + 1)
    ])
    
    # Pad to match original length
    pad_len = len(losses) - len(rolling_mean)
    rolling_mean = np.concatenate([np.full(pad_len, np.nan), rolling_mean])
    rolling_std = np.concatenate([np.full(pad_len, np.nan), rolling_std])
    
    return {
        'rolling_mean': rolling_mean,
        'rolling_std': rolling_std
    }
