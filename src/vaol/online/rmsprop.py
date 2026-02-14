"""
RMSProp-like online learning algorithm.
"""

from typing import Dict, Optional

import numpy as np

from vaol.losses.base import Loss
from vaol.online.base import OnlineLearner
from vaol.utils.math import safe_sqrt


class RMSProp(OnlineLearner):
    """
    RMSProp-like adaptive learning rate.
    
    Uses exponential moving average of squared gradient norms to adapt
    the learning rate.
    
    Update rule:
        v_t = beta * v_{t-1} + (1 - beta) * ||grad_t||^2
        eta_t = eta0 / sqrt(eps + v_t)
        w_{t+1} = Proj(w_t - eta_t * grad_t)
    
    Note: This is a simplified scalar version. Original RMSProp uses
    per-coordinate adaptation.
    """
    
    def __init__(
        self,
        d: int,
        loss: Loss,
        eta0: float = 0.1,
        beta: float = 0.9,
        eps: float = 1e-8,
        eta_min: float = 1e-4,
        eta_max: Optional[float] = None,
        constraint_radius: float = 10.0,
        name: Optional[str] = None
    ):
        """
        Initialize RMSProp.
        
        Args:
            d: Feature dimension
            loss: Loss function
            eta0: Base learning rate
            beta: Decay factor for EMA (higher = more memory)
            eps: Small constant for numerical stability
            eta_min: Minimum learning rate
            eta_max: Maximum learning rate (default: eta0)
            constraint_radius: L2 ball radius
            name: Instance name
        """
        super().__init__(
            d=d,
            loss=loss,
            constraint_radius=constraint_radius,
            name=name or "RMSProp"
        )
        self.eta0 = eta0
        self.beta = beta
        self.eps = eps
        self.eta_min = eta_min
        self.eta_max = eta_max if eta_max is not None else eta0
        
        # EMA of squared gradient norm
        self.v = 0.0
        self._current_eta = eta0
    
    def get_learning_rate(self) -> float:
        """Return current adaptive learning rate."""
        return self._current_eta
    
    def update_state(
        self,
        x: np.ndarray,
        y: float,
        y_hat: float,
        grad: np.ndarray,
        loss_val: float
    ) -> Dict[str, float]:
        """
        Update EMA of squared gradient norm.
        
        Args:
            x: Feature vector
            y: True value
            y_hat: Predicted value
            grad: Gradient
            loss_val: Loss
            
        Returns:
            Dict with v_t value
        """
        grad_norm_sq = float(np.dot(grad, grad))
        
        # Update EMA: v_t = beta * v_{t-1} + (1-beta) * ||grad||^2
        self.v = self.beta * self.v + (1 - self.beta) * grad_norm_sq
        
        # Update learning rate with clipping: eta_t = clip(eta0 / sqrt(eps + v_t), eta_min, eta_max)
        raw_eta = self.eta0 / np.sqrt(self.eps + self.v)
        self._current_eta = np.clip(raw_eta, self.eta_min, self.eta_max)
        
        return {
            'v': self.v,
            'grad_norm_sq': grad_norm_sq
        }
    
    def _reset_state(self) -> None:
        """Reset EMA."""
        self.v = 0.0
        self._current_eta = self.eta0
