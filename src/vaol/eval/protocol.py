"""
Evaluation protocol for online learning experiments.
"""

import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from vaol.data.base import TimeSeriesDataset
from vaol.losses.base import Loss
from vaol.online.base import OnlineLearner, StepLog
from vaol.utils.metrics import compute_summary_metrics


@dataclass
class RunResult:
    """
    Container for online learning run results.
    
    Attributes:
        learner_name: Name of the learner
        logs_df: DataFrame with per-step logs
        summary: Dict of summary metrics
        n_restarts: Number of restarts (if applicable)
        runtime_sec: Total runtime in seconds
        detector_events: List of timesteps when detector fired (if applicable)
    """
    learner_name: str
    logs_df: pd.DataFrame
    summary: Dict[str, Any]
    n_restarts: int = 0
    runtime_sec: float = 0.0
    detector_events: List[int] = field(default_factory=list)
    
    def __repr__(self) -> str:
        return (
            f"RunResult(learner={self.learner_name}, "
            f"T={len(self.logs_df)}, "
            f"avg_loss={self.summary.get('average_loss', 0):.4f})"
        )


def run_online_evaluation(
    learner: OnlineLearner,
    dataset: TimeSeriesDataset,
    oracle_losses: Optional[np.ndarray] = None,
    verbose: bool = False
) -> RunResult:
    """
    Run online evaluation loop.
    
    For t = 0, 1, ..., T-1:
        1. Get features x_t and target y_t from dataset
        2. Learner predicts y_hat_t
        3. Learner observes y_t and updates
        4. Log all values
    
    Args:
        learner: Online learner to evaluate
        dataset: Prepared dataset with features and targets
        oracle_losses: Optional pre-computed oracle losses for regret
        verbose: Whether to print progress
        
    Returns:
        RunResult with logs and metrics
    """
    start_time = time.time()
    
    logs: List[Dict[str, Any]] = []
    T = dataset.T
    
    for t in range(T):
        x_t, y_t = dataset.get_sample(t)
        
        # Run one step
        step_log = learner.step(x_t, y_t)
        
        # Store log
        logs.append(step_log.to_dict())
        
        if verbose and (t + 1) % 1000 == 0:
            avg_loss = np.mean([log['loss'] for log in logs])
            print(f"  Step {t+1}/{T}, avg_loss={avg_loss:.4f}")
    
    runtime = time.time() - start_time
    
    # Convert to DataFrame
    logs_df = pd.DataFrame(logs)
    
    # Get number of restarts if applicable
    n_restarts = 0
    if hasattr(learner, 'n_restarts'):
        n_restarts = learner.n_restarts
    elif 'n_restarts' in logs_df.columns:
        n_restarts = int(logs_df['n_restarts'].iloc[-1])
    
    # Get regime IDs if available
    regime_ids = None
    if 'regime_ids' in dataset.meta:
        regime_ids = dataset.meta['regime_ids']
        if len(regime_ids) != len(logs_df):
            regime_ids = None
    
    # Compute summary metrics
    summary = compute_summary_metrics(
        logs_df=logs_df,
        oracle_losses=oracle_losses,
        regime_ids=regime_ids,
        n_restarts=n_restarts,
        runtime_sec=runtime
    )
    
    # Extract detector events if learner has restart wrapper
    detector_events = []
    if hasattr(learner, 'detector') and hasattr(learner.detector, 'detection_times'):
        detector_events = learner.detector.detection_times
    elif hasattr(learner, 'detection_times'):
        detector_events = learner.detection_times
    
    return RunResult(
        learner_name=learner.name,
        logs_df=logs_df,
        summary=summary,
        n_restarts=n_restarts,
        runtime_sec=runtime,
        detector_events=detector_events
    )


def evaluate_learner(
    learner: OnlineLearner,
    dataset: TimeSeriesDataset,
    loss: Loss,
    oracle_window: int = 100,
    oracle_ridge_alpha: float = 0.01,
    compute_oracle: bool = True,
    verbose: bool = False
) -> RunResult:
    """
    Full evaluation with optional oracle comparison.
    
    Args:
        learner: Online learner to evaluate
        dataset: Dataset
        loss: Loss function (for oracle)
        oracle_window: Window size for rolling oracle
        oracle_ridge_alpha: Ridge parameter for oracle
        compute_oracle: Whether to compute oracle losses
        verbose: Print progress
        
    Returns:
        RunResult with all metrics
    """
    from vaol.eval.oracles import RollingOracle
    
    # Compute oracle losses if requested
    oracle_losses = None
    if compute_oracle:
        oracle = RollingOracle(
            d=dataset.d,
            window_size=oracle_window,
            ridge_alpha=oracle_ridge_alpha
        )
        oracle_losses = oracle.compute_losses(dataset, loss)
    
    # Run evaluation
    result = run_online_evaluation(
        learner=learner,
        dataset=dataset,
        oracle_losses=oracle_losses,
        verbose=verbose
    )
    
    # Add oracle losses to logs if computed
    if oracle_losses is not None:
        result.logs_df['oracle_loss'] = oracle_losses
        result.logs_df['regret'] = result.logs_df['loss'] - oracle_losses
        result.logs_df['cumulative_regret'] = result.logs_df['regret'].cumsum()
    
    return result


def evaluate_multiple_learners(
    learners: List[OnlineLearner],
    dataset: TimeSeriesDataset,
    loss: Loss,
    oracle_window: int = 100,
    oracle_ridge_alpha: float = 0.01,
    verbose: bool = True
) -> List[RunResult]:
    """
    Evaluate multiple learners on same dataset.
    
    Computes oracle losses once and reuses.
    
    Args:
        learners: List of learners to evaluate
        dataset: Dataset
        loss: Loss function
        oracle_window: Oracle window size
        oracle_ridge_alpha: Oracle ridge parameter
        verbose: Print progress
        
    Returns:
        List of RunResults
    """
    from vaol.eval.oracles import RollingOracle
    
    # Compute oracle losses once
    if verbose:
        print("Computing oracle losses...")
    oracle = RollingOracle(
        d=dataset.d,
        window_size=oracle_window,
        ridge_alpha=oracle_ridge_alpha
    )
    oracle_losses = oracle.compute_losses(dataset, loss)
    
    # Evaluate each learner
    results = []
    for learner in learners:
        if verbose:
            print(f"Evaluating {learner.name}...")
        
        # Reset learner
        learner.reset()
        
        result = run_online_evaluation(
            learner=learner,
            dataset=dataset,
            oracle_losses=oracle_losses,
            verbose=False
        )
        
        # Add oracle info
        result.logs_df['oracle_loss'] = oracle_losses
        result.logs_df['regret'] = result.logs_df['loss'] - oracle_losses
        result.logs_df['cumulative_regret'] = result.logs_df['regret'].cumsum()
        
        results.append(result)
        
        if verbose:
            print(f"  avg_loss={result.summary['average_loss']:.4f}, "
                  f"regret_proxy={result.summary.get('regret_proxy', 0):.2f}")
    
    return results
