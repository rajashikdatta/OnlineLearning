"""
Online Gradient Descent with fixed learning rate.
"""

from typing import Dict, Optional

import numpy as np

from vaol.losses.base import Loss
from vaol.online.base import OnlineLearner


class OGD(OnlineLearner):
    """
    Online Gradient Descent with fixed step size.
    
    Update rule:
        w_{t+1} = Proj(w_t - eta * grad_t)
    
    where Proj projects onto the L2 ball constraint.
    """
    
    def __init__(
        self,
        d: int,
        loss: Loss,
        eta: float = 0.1,
        constraint_radius: float = 10.0,
        name: Optional[str] = None
    ):
        """
        Initialize OGD.
        
        Args:
            d: Feature dimension
            loss: Loss function
            eta: Fixed learning rate
            constraint_radius: L2 ball radius
            name: Instance name
        """
        super().__init__(
            d=d,
            loss=loss,
            constraint_radius=constraint_radius,
            name=name or "OGD"
        )
        self.eta = eta
    
    def get_learning_rate(self) -> float:
        """Return fixed learning rate."""
        return self.eta
    
    def update_state(
        self,
        x: np.ndarray,
        y: float,
        y_hat: float,
        grad: np.ndarray,
        loss_val: float
    ) -> Dict[str, float]:
        """
        Update state (no-op for fixed learning rate OGD).
        
        Args:
            x: Feature vector
            y: True value
            y_hat: Predicted value
            grad: Gradient
            loss_val: Loss
            
        Returns:
            Empty dict (no extra logging)
        """
        return {}
    
    def _reset_state(self) -> None:
        """Reset state (no-op for OGD)."""
        pass
