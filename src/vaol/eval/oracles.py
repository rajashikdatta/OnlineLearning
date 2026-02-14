"""
Oracle comparators for regret computation.
"""

from typing import Optional

import numpy as np

from vaol.data.base import TimeSeriesDataset
from vaol.losses.base import Loss
from vaol.models.linear import RidgePredictor


class RollingOracle:
    """
    Rolling window oracle for regret computation.
    
    At each time t, fits ridge regression on a rolling window
    of size W ending at t-1, then predicts y_t.
    
    This serves as a "hindsight" comparator that can adapt
    to local structure in the data.
    """
    
    def __init__(
        self,
        d: int,
        window_size: int = 100,
        ridge_alpha: float = 0.01,
        min_samples: int = 10
    ):
        """
        Initialize rolling oracle.
        
        Args:
            d: Feature dimension
            window_size: Size of rolling window
            ridge_alpha: Ridge regularization
            min_samples: Minimum samples before making predictions
        """
        self.d = d
        self.window_size = window_size
        self.ridge_alpha = ridge_alpha
        self.min_samples = min_samples
        
        self.predictor = RidgePredictor(d=d, ridge_alpha=ridge_alpha)
    
    def compute_losses(
        self,
        dataset: TimeSeriesDataset,
        loss: Loss
    ) -> np.ndarray:
        """
        Compute oracle losses for entire dataset.
        
        Args:
            dataset: Dataset with features and targets
            loss: Loss function to use
            
        Returns:
            Array of oracle losses, shape (T,)
        """
        T = dataset.T
        losses = np.zeros(T)
        
        for t in range(T):
            x_t, y_t = dataset.get_sample(t)
            
            if t < self.min_samples:
                # Not enough data yet - use zero prediction
                y_hat = 0.0
            else:
                # Fit on window ending at t-1
                start = max(0, t - self.window_size)
                end = t
                
                # Get window data
                X_window = dataset.X[start:end]
                y_window = dataset.y[dataset.t_start + start:dataset.t_start + end]
                
                # Fit and predict
                self.predictor.fit(X_window, y_window)
                y_hat = self.predictor.predict(x_t)
            
            losses[t] = loss(y_hat, y_t)
        
        return losses
    
    def compute_predictions(
        self,
        dataset: TimeSeriesDataset
    ) -> np.ndarray:
        """
        Compute oracle predictions for entire dataset.
        
        Args:
            dataset: Dataset
            
        Returns:
            Array of predictions, shape (T,)
        """
        T = dataset.T
        predictions = np.zeros(T)
        
        for t in range(T):
            x_t, _ = dataset.get_sample(t)
            
            if t < self.min_samples:
                predictions[t] = 0.0
            else:
                start = max(0, t - self.window_size)
                end = t
                
                X_window = dataset.X[start:end]
                y_window = dataset.y[dataset.t_start + start:dataset.t_start + end]
                
                self.predictor.fit(X_window, y_window)
                predictions[t] = self.predictor.predict(x_t)
        
        return predictions


class BatchOracle:
    """
    Batch oracle that has access to all data.
    
    Fits ridge regression on entire dataset for comparison.
    This is the "best in hindsight" comparator.
    """
    
    def __init__(self, d: int, ridge_alpha: float = 0.01):
        """
        Initialize batch oracle.
        
        Args:
            d: Feature dimension
            ridge_alpha: Ridge regularization
        """
        self.d = d
        self.ridge_alpha = ridge_alpha
        self.predictor = RidgePredictor(d=d, ridge_alpha=ridge_alpha)
        self._fitted = False
    
    def fit(self, dataset: TimeSeriesDataset) -> None:
        """
        Fit on entire dataset.
        
        Args:
            dataset: Dataset
        """
        X = dataset.X
        y = dataset.y[dataset.t_start:]
        self.predictor.fit(X, y)
        self._fitted = True
    
    def compute_losses(
        self,
        dataset: TimeSeriesDataset,
        loss: Loss
    ) -> np.ndarray:
        """
        Compute oracle losses.
        
        Args:
            dataset: Dataset
            loss: Loss function
            
        Returns:
            Array of losses
        """
        if not self._fitted:
            self.fit(dataset)
        
        T = dataset.T
        losses = np.zeros(T)
        
        for t in range(T):
            x_t, y_t = dataset.get_sample(t)
            y_hat = self.predictor.predict(x_t)
            losses[t] = loss(y_hat, y_t)
        
        return losses
    
    def get_weights(self) -> np.ndarray:
        """Get fitted weights."""
        if not self._fitted:
            raise ValueError("Oracle not fitted yet")
        return self.predictor.w.copy()


class PerRegimeOracle:
    """
    Oracle that knows the regime structure (for synthetic data).
    
    Fits separate ridge regressions for each regime.
    """
    
    def __init__(self, d: int, ridge_alpha: float = 0.01):
        """
        Initialize per-regime oracle.
        
        Args:
            d: Feature dimension
            ridge_alpha: Ridge regularization
        """
        self.d = d
        self.ridge_alpha = ridge_alpha
        self.predictors = {}
    
    def compute_losses(
        self,
        dataset: TimeSeriesDataset,
        loss: Loss
    ) -> np.ndarray:
        """
        Compute oracle losses using regime information.
        
        Args:
            dataset: Dataset (must have 'regime_ids' in meta)
            loss: Loss function
            
        Returns:
            Array of losses
        """
        if 'regime_ids' not in dataset.meta:
            raise ValueError("Dataset must have regime_ids in metadata")
        
        regime_ids = dataset.meta['regime_ids']
        T = dataset.T
        
        # First pass: fit each regime
        unique_regimes = np.unique(regime_ids)
        for regime in unique_regimes:
            mask = regime_ids == regime
            X_regime = dataset.X[mask]
            y_regime = dataset.y[dataset.t_start:][mask]
            
            if len(X_regime) > self.d:
                predictor = RidgePredictor(d=self.d, ridge_alpha=self.ridge_alpha)
                predictor.fit(X_regime, y_regime)
                self.predictors[regime] = predictor
        
        # Second pass: compute losses
        losses = np.zeros(T)
        for t in range(T):
            x_t, y_t = dataset.get_sample(t)
            regime = regime_ids[t]
            
            if regime in self.predictors:
                y_hat = self.predictors[regime].predict(x_t)
            else:
                y_hat = 0.0
            
            losses[t] = loss(y_hat, y_t)
        
        return losses
