"""
Volatility-Adaptive Online Mirror Descent (VA-OMD).

The proposed method that adapts learning rates based on detected volatility.
"""

from typing import Dict, Optional

import numpy as np

from vaol.losses.base import Loss
from vaol.online.base import OnlineLearner


class VAOMD(OnlineLearner):
    """
    Volatility-Adaptive Online Mirror Descent.
    
    Adapts learning rate based on estimated volatility signals:
    - Residual volatility: tracks squared prediction errors
    - Gradient volatility: tracks squared gradient norms
    
    Volatility signal (EMA):
        s_t = alpha * s_{t-1} + (1 - alpha) * signal_t^2
    
    Discounted cumulative volatility:
        S_t = rho * S_{t-1} + s_t
    
    Step size rule:
        eta_t = clip(eta0 / sqrt(eps + S_t), eta_min, eta_max)
    
    Update (Euclidean case):
        w_{t+1} = Proj(w_t - eta_t * grad_t)
    """
    
    def __init__(
        self,
        d: int,
        loss: Loss,
        eta0: float = 0.1,
        alpha: float = 0.1,
        rho: float = 0.995,
        eps: float = 1e-8,
        eta_min: float = 1e-4,
        eta_max: Optional[float] = None,
        volatility_mode: str = "residual",
        constraint_radius: float = 10.0,
        name: Optional[str] = None
    ):
        """
        Initialize VA-OMD.
        
        Args:
            d: Feature dimension
            loss: Loss function
            eta0: Base learning rate
            alpha: EMA decay for volatility (higher = more memory)
            rho: Discount factor for cumulative volatility (0 < rho < 1)
            eps: Small constant for numerical stability
            eta_min: Minimum learning rate
            eta_max: Maximum learning rate (default: eta0)
            volatility_mode: "residual" or "gradient"
            constraint_radius: L2 ball radius
            name: Instance name
        """
        super().__init__(
            d=d,
            loss=loss,
            constraint_radius=constraint_radius,
            name=name or f"VA-OMD_{volatility_mode}"
        )
        
        if volatility_mode not in ["residual", "gradient"]:
            raise ValueError(f"volatility_mode must be 'residual' or 'gradient', got {volatility_mode}")
        
        self.eta0 = eta0
        self.alpha = alpha
        self.rho = rho
        self.eps = eps
        self.eta_min = eta_min
        self.eta_max = eta_max if eta_max is not None else eta0
        self.volatility_mode = volatility_mode
        
        # Volatility tracking
        self.s = 0.0  # EMA of volatility signal
        self.S = 0.0  # Discounted cumulative volatility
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
        Update volatility estimates and learning rate.
        
        Args:
            x: Feature vector
            y: True value
            y_hat: Predicted value
            grad: Gradient
            loss_val: Loss
            
        Returns:
            Dict with volatility metrics
        """
        # Compute volatility signal based on mode
        if self.volatility_mode == "residual":
            residual = y_hat - y
            signal = residual * residual
        else:  # gradient mode
            signal = float(np.dot(grad, grad))
        
        # Update EMA of volatility: s_t = alpha * s_{t-1} + (1-alpha) * signal
        self.s = self.alpha * self.s + (1 - self.alpha) * signal
        
        # Discounted accumulation: S_t = rho * S_{t-1} + s_t
        self.S = self.rho * self.S + self.s
        
        # Update learning rate with clipping: eta_t = clip(eta0 / sqrt(eps + S_t), eta_min, eta_max)
        raw_eta = self.eta0 / np.sqrt(self.eps + self.S)
        self._current_eta = np.clip(raw_eta, self.eta_min, self.eta_max)
        
        return {
            's': self.s,
            'S': self.S,
            'signal': signal
        }
    
    def _reset_state(self) -> None:
        """Reset volatility tracking."""
        self.s = 0.0
        self.S = 0.0
        self._current_eta = self.eta0
    
    def soft_reset(self, reset_weights: bool = False) -> None:
        """
        Soft reset: reset volatility tracking but optionally keep weights.
        
        Used by drift detectors to restart adaptation.
        
        Args:
            reset_weights: If True, also reset weights to zero
        """
        self.s = 0.0
        self.S = 0.0
        self._current_eta = self.eta0
        
        if reset_weights:
            self.predictor.reset()
    
    def get_volatility_state(self) -> Dict[str, float]:
        """Get current volatility state for monitoring."""
        return {
            's': self.s,
            'S': self.S,
            'eta': self._current_eta
        }
