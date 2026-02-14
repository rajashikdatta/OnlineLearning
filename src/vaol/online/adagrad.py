"""
AdaGrad online learning algorithm.
"""

from typing import Dict, Optional

import numpy as np

from vaol.losses.base import Loss
from vaol.online.base import OnlineLearner
from vaol.utils.math import safe_sqrt


class AdaGrad(OnlineLearner):
    """
    AdaGrad: Adaptive Gradient Algorithm.
    
    Accumulates squared gradients and uses them to scale learning rate
    per-coordinate.
    
    Update rule:
        G_t = G_{t-1} + grad_t^2  (element-wise)
        w_{t+1} = Proj(w_t - eta0 * grad_t / sqrt(eps + G_t))
    
    References:
        Duchi, Hazan, Singer. "Adaptive Subgradient Methods for Online Learning
        and Stochastic Optimization." JMLR 2011.
    """
    
    def __init__(
        self,
        d: int,
        loss: Loss,
        eta0: float = 0.1,
        eps: float = 1e-8,
        eta_min: float = 1e-4,
        eta_max: Optional[float] = None,
        constraint_radius: float = 10.0,
        name: Optional[str] = None
    ):
        """
        Initialize AdaGrad.
        
        Args:
            d: Feature dimension
            loss: Loss function
            eta0: Base learning rate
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
            name=name or "AdaGrad"
        )
        self.eta0 = eta0
        self.eps = eps
        self.eta_min = eta_min
        self.eta_max = eta_max if eta_max is not None else eta0
        
        # Accumulated squared gradients
        self.G = np.zeros(d)
    
    def get_learning_rate(self) -> float:
        """
        Return effective learning rate (averaged across dimensions).
        
        For logging purposes, returns clipped eta0 / sqrt(eps + mean(G))
        """
        mean_G = np.mean(self.G) if self.t > 0 else 0.0
        raw_eta = self.eta0 / np.sqrt(self.eps + mean_G)
        return float(np.clip(raw_eta, self.eta_min, self.eta_max))
    
    def update_state(
        self,
        x: np.ndarray,
        y: float,
        y_hat: float,
        grad: np.ndarray,
        loss_val: float
    ) -> Dict[str, float]:
        """
        Update accumulated squared gradient.
        
        Args:
            x: Feature vector
            y: True value
            y_hat: Predicted value
            grad: Gradient
            loss_val: Loss
            
        Returns:
            Dict with accumulated gradient sum
        """
        # Accumulate squared gradient (element-wise)
        self.G = self.G + grad ** 2
        
        return {'G_sum': float(np.sum(self.G))}
    
    def step(self, x: np.ndarray, y: float):
        """
        Override step to use per-coordinate learning rates.
        """
        # Predict
        y_hat = self.predict(x)
        
        # Compute loss and gradient
        loss_val, grad = self.loss.loss_and_gradient(y_hat, y, x)
        residual = y_hat - y
        grad_norm = float(np.linalg.norm(grad))
        
        # Get effective learning rate for logging
        eta = self.get_learning_rate()
        
        # Update accumulated gradients
        extra = self.update_state(x, y, y_hat, grad, loss_val)
        
        # Per-coordinate adaptive update with clipping
        # w_{t+1} = w_t - eta_t * grad where eta_t = clip(eta0 / sqrt(eps + G), eta_min, eta_max)
        eta_vector = self.eta0 / safe_sqrt(self.G, self.eps)
        eta_vector = np.clip(eta_vector, self.eta_min, self.eta_max)
        adaptive_grad = grad * eta_vector / self.eta0  # Normalize back
        self.predictor.update(-self.eta0 * adaptive_grad)
        
        # Increment time
        self.t += 1
        
        # Create log
        from vaol.online.base import StepLog
        log = StepLog(
            t=self.t,
            y_hat=y_hat,
            y=y,
            loss=loss_val,
            residual=residual,
            eta=eta,
            grad_norm=grad_norm,
            w_norm=self.predictor.norm,
            extra=extra
        )
        
        return log
    
    def _reset_state(self) -> None:
        """Reset accumulated gradients."""
        self.G = np.zeros(self.d)
