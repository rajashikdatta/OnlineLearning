"""
Volatility-Scaled AdaGrad (VS-AdaGrad) online learning algorithm.
"""

from typing import Dict, Optional

import numpy as np

from vaol.losses.base import Loss
from vaol.online.base import OnlineLearner
from vaol.utils.math import safe_sqrt


class VSAdaGrad(OnlineLearner):
    """
    Volatility-Scaled AdaGrad (VS-AdaGrad).
    
    Combines AdaGrad's per-coordinate accumulator with a global volatility-based
    multiplier to adapt to non-stationary environments.
    
    Update rule:
        # AdaGrad component (per-coordinate)
        G_t = G_{t-1} + grad_t^2  (element-wise)
        eta_coord = eta0 / sqrt(eps + G_t)
        
        # Volatility component (global multiplier)
        s_t = alpha * s_{t-1} + (1 - alpha) * signal_t^2
        S_t = rho * S_{t-1} + s_t
        gamma_t = clip(1 / sqrt(eps + S_t), gamma_min, gamma_max)
        
        # Combined update
        w_{t+1} = Proj(w_t - gamma_t * eta_coord * grad_t)
    
    The global multiplier gamma_t scales the entire AdaGrad step based on
    detected volatility, allowing faster adaptation after drift.
    """
    
    def __init__(
        self,
        d: int,
        loss: Loss,
        eta0: float = 0.1,
        eps: float = 1e-8,
        eta_min: float = 1e-4,
        eta_max: Optional[float] = None,
        alpha: float = 0.1,
        rho: float = 0.995,
        gamma_min: float = 0.1,
        gamma_max: float = 2.0,
        volatility_mode: str = "residual",
        constraint_radius: float = 10.0,
        name: Optional[str] = None
    ):
        """
        Initialize VS-AdaGrad.
        
        Args:
            d: Feature dimension
            loss: Loss function
            eta0: Base AdaGrad learning rate
            eps: Small constant for numerical stability
            eta_min: Minimum per-coordinate learning rate
            eta_max: Maximum per-coordinate learning rate (default: eta0)
            alpha: Smoothing factor for volatility signal (0 < alpha < 1)
            rho: Discount factor for volatility accumulator (0 < rho < 1)
            gamma_min: Minimum global multiplier
            gamma_max: Maximum global multiplier
            volatility_mode: "residual" or "gradient"
            constraint_radius: L2 ball radius
            name: Instance name
        """
        super().__init__(
            d=d,
            loss=loss,
            constraint_radius=constraint_radius,
            name=name or "VS-AdaGrad"
        )
        self.eta0 = eta0
        self.eps = eps
        self.eta_min = eta_min
        self.eta_max = eta_max if eta_max is not None else eta0
        self.alpha = alpha
        self.rho = rho
        self.gamma_min = gamma_min
        self.gamma_max = gamma_max
        self.volatility_mode = volatility_mode
        
        # AdaGrad component: accumulated squared gradients (per-coordinate)
        self.G = np.zeros(d)
        
        # Volatility component: discounted accumulator (global scalar)
        self.s = 0.0  # Current volatility signal
        self.S = 0.0  # Discounted accumulator
        self._current_gamma = 1.0  # Global multiplier
    
    def get_learning_rate(self) -> float:
        """
        Return effective learning rate (averaged).
        
        For logging, returns gamma * mean(eta_coord)
        """
        mean_G = np.mean(self.G) if self.t > 0 else 0.0
        mean_eta_coord = self.eta0 / np.sqrt(self.eps + mean_G)
        mean_eta_coord = float(np.clip(mean_eta_coord, self.eta_min, self.eta_max))
        return self._current_gamma * mean_eta_coord
    
    def update_state(
        self,
        x: np.ndarray,
        y: float,
        y_hat: float,
        grad: np.ndarray,
        loss_val: float
    ) -> Dict[str, float]:
        """
        Update AdaGrad accumulator and volatility state.
        
        Args:
            x: Feature vector
            y: True value
            y_hat: Predicted value
            grad: Gradient
            loss_val: Loss
            
        Returns:
            Dict with volatility and AdaGrad stats
        """
        # Update AdaGrad accumulator (per-coordinate)
        self.G = self.G + grad ** 2
        
        # Update volatility signal
        if self.volatility_mode == "residual":
            residual = y_hat - y
            signal = residual ** 2
        elif self.volatility_mode == "gradient":
            signal = np.sum(grad ** 2)
        else:
            raise ValueError(f"Unknown volatility_mode: {self.volatility_mode}")
        
        # EWMA smoothing
        self.s = self.alpha * signal + (1 - self.alpha) * self.s
        
        # Discounted accumulator
        self.S = self.rho * self.S + self.s
        
        # Compute global multiplier
        raw_gamma = 1.0 / np.sqrt(self.eps + self.S)
        self._current_gamma = float(np.clip(raw_gamma, self.gamma_min, self.gamma_max))
        
        return {
            's': float(self.s),
            'S': float(self.S),
            'gamma': self._current_gamma,
            'G_sum': float(np.sum(self.G))
        }
    
    def step(self, x: np.ndarray, y: float):
        """
        Perform one step of VS-AdaGrad.
        """
        # Predict
        y_hat = self.predict(x)
        
        # Compute loss and gradient
        loss_val, grad = self.loss.loss_and_gradient(y_hat, y, x)
        residual = y_hat - y
        grad_norm = float(np.linalg.norm(grad))
        
        # Get effective learning rate for logging
        eta = self.get_learning_rate()
        
        # Update state (AdaGrad + volatility)
        extra = self.update_state(x, y, y_hat, grad, loss_val)
        
        # Compute per-coordinate adaptive rates
        eta_vector = self.eta0 / safe_sqrt(self.G, self.eps)
        eta_vector = np.clip(eta_vector, self.eta_min, self.eta_max)
        
        # Apply global volatility multiplier
        scaled_eta_vector = self._current_gamma * eta_vector
        
        # Update weights
        adaptive_grad = grad * scaled_eta_vector / self.eta0  # Normalize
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
        """Reset AdaGrad accumulator and volatility state."""
        self.G = np.zeros(self.d)
        self.s = 0.0
        self.S = 0.0
        self._current_gamma = 1.0
