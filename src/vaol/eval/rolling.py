"""
Rolling window evaluation utilities.
"""

from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from vaol.data.base import TimeSeriesDataset


class RollingEvaluator:
    """
    Evaluator that computes rolling/windowed statistics.
    
    Useful for analyzing how performance varies over time,
    especially around drift points.
    """
    
    def __init__(self, window_size: int = 100):
        """
        Initialize evaluator.
        
        Args:
            window_size: Size of rolling window
        """
        self.window_size = window_size
    
    def compute_rolling_loss(
        self,
        losses: np.ndarray
    ) -> np.ndarray:
        """
        Compute rolling average loss.
        
        Args:
            losses: Array of per-step losses
            
        Returns:
            Rolling average, shape same as losses (NaN for early values)
        """
        n = len(losses)
        rolling = np.full(n, np.nan)
        
        for t in range(self.window_size - 1, n):
            start = t - self.window_size + 1
            rolling[t] = np.mean(losses[start:t+1])
        
        return rolling
    
    def compute_rolling_regret(
        self,
        algo_losses: np.ndarray,
        oracle_losses: np.ndarray
    ) -> np.ndarray:
        """
        Compute rolling average regret.
        
        Args:
            algo_losses: Algorithm losses
            oracle_losses: Oracle losses
            
        Returns:
            Rolling average regret
        """
        regret = algo_losses - oracle_losses
        return self.compute_rolling_loss(regret)
    
    def compute_regime_statistics(
        self,
        logs_df: pd.DataFrame,
        regime_ids: np.ndarray
    ) -> pd.DataFrame:
        """
        Compute statistics per regime.
        
        Args:
            logs_df: DataFrame with 'loss' column
            regime_ids: Regime ID for each time step
            
        Returns:
            DataFrame with per-regime statistics
        """
        if len(logs_df) != len(regime_ids):
            raise ValueError("Length mismatch between logs and regime_ids")
        
        df = logs_df.copy()
        df['regime'] = regime_ids
        
        stats = df.groupby('regime').agg({
            'loss': ['mean', 'std', 'sum', 'count'],
            'eta': ['mean', 'min', 'max'],
        }).reset_index()
        
        # Flatten column names
        stats.columns = ['_'.join(col).strip('_') for col in stats.columns.values]
        
        return stats
    
    def detect_changepoint_effects(
        self,
        losses: np.ndarray,
        changepoints: List[int],
        window_before: int = 50,
        window_after: int = 100
    ) -> List[Dict]:
        """
        Analyze loss behavior around changepoints.
        
        Args:
            losses: Array of losses
            changepoints: List of changepoint times
            window_before: Window size before changepoint
            window_after: Window size after changepoint
            
        Returns:
            List of dicts with before/after statistics
        """
        results = []
        n = len(losses)
        
        for cp in changepoints:
            if cp < 0 or cp >= n:
                continue
            
            # Window before
            start_before = max(0, cp - window_before)
            losses_before = losses[start_before:cp]
            
            # Window after
            end_after = min(n, cp + window_after)
            losses_after = losses[cp:end_after]
            
            result = {
                'changepoint': cp,
                'loss_before_mean': float(np.mean(losses_before)) if len(losses_before) > 0 else np.nan,
                'loss_before_std': float(np.std(losses_before)) if len(losses_before) > 0 else np.nan,
                'loss_after_mean': float(np.mean(losses_after)) if len(losses_after) > 0 else np.nan,
                'loss_after_std': float(np.std(losses_after)) if len(losses_after) > 0 else np.nan,
            }
            
            # Recovery time: time until loss returns to pre-changepoint level
            if len(losses_before) > 0 and len(losses_after) > 0:
                threshold = np.mean(losses_before) + 2 * np.std(losses_before)
                recovery_time = -1
                for i, loss in enumerate(losses_after):
                    if loss < threshold:
                        recovery_time = i
                        break
                result['recovery_time'] = recovery_time
            
            results.append(result)
        
        return results


def compute_adaptation_speed(
    eta_values: np.ndarray,
    changepoints: List[int],
    window: int = 50
) -> Dict[int, float]:
    """
    Measure how quickly learning rate adapts after changepoints.
    
    Args:
        eta_values: Array of learning rates over time
        changepoints: List of changepoint times
        window: Window to analyze after each changepoint
        
    Returns:
        Dict mapping changepoint -> adaptation speed metric
    """
    results = {}
    n = len(eta_values)
    
    for cp in changepoints:
        if cp < 0 or cp >= n:
            continue
        
        end = min(n, cp + window)
        eta_after = eta_values[cp:end]
        
        if len(eta_after) > 1:
            # Measure how much eta changes in the window
            eta_change = eta_after[0] - eta_after[-1]
            results[cp] = float(eta_change)
    
    return results
