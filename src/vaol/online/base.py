"""
Base class for online learning algorithms.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, Optional

import numpy as np

from vaol.losses.base import Loss
from vaol.models.linear import LinearPredictor


@dataclass
class StepLog:
    """
    Log entry for a single online learning step.
    
    Attributes:
        t: Time step
        y_hat: Prediction
        y: True value
        loss: Loss value
        residual: Prediction error (y_hat - y)
        eta: Learning rate used
        grad_norm: Norm of gradient
        w_norm: Norm of weights
        extra: Any additional logged values
    """
    t: int
    y_hat: float
    y: float
    loss: float
    residual: float
    eta: float
    grad_norm: float
    w_norm: float
    extra: Dict[str, float] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        d = {
            't': self.t,
            'y_hat': self.y_hat,
            'y': self.y,
            'loss': self.loss,
            'residual': self.residual,
            'eta': self.eta,
            'grad_norm': self.grad_norm,
            'w_norm': self.w_norm,
        }
        d.update(self.extra)
        return d


class OnlineLearner(ABC):
    """
    Abstract base class for online learning algorithms.
    
    Implements the template for online convex optimization:
    1. Receive features x_t
    2. Predict y_hat_t = <w_t, x_t>
    3. Observe y_t
    4. Compute loss and gradient
    5. Update w_t -> w_{t+1}
    """
    
    def __init__(
        self,
        d: int,
        loss: Loss,
        constraint_radius: float = 10.0,
        name: Optional[str] = None
    ):
        """
        Initialize learner.
        
        Args:
            d: Feature dimension
            loss: Loss function
            constraint_radius: L2 ball constraint radius
            name: Name for this learner instance
        """
        self.d = d
        self.loss = loss
        self.constraint_radius = constraint_radius
        self.name = name or self.__class__.__name__
        
        self.predictor = LinearPredictor(d=d, radius=constraint_radius)
        self.t = 0
    
    @abstractmethod
    def get_learning_rate(self) -> float:
        """
        Get current learning rate.
        
        Returns:
            Current eta value
        """
        pass
    
    @abstractmethod
    def update_state(
        self,
        x: np.ndarray,
        y: float,
        y_hat: float,
        grad: np.ndarray,
        loss_val: float
    ) -> Dict[str, float]:
        """
        Update internal state after observing (x, y) and computing gradient.
        
        This is where adaptive algorithms update their step size parameters.
        
        Args:
            x: Feature vector
            y: True value
            y_hat: Predicted value
            grad: Gradient vector
            loss_val: Loss value
            
        Returns:
            Dict of extra values to log
        """
        pass
    
    def predict(self, x: np.ndarray) -> float:
        """
        Make prediction.
        
        Args:
            x: Feature vector
            
        Returns:
            Predicted value
        """
        return self.predictor.predict(x)
    
    def step(self, x: np.ndarray, y: float) -> StepLog:
        """
        Perform one online learning step.
        
        Args:
            x: Feature vector
            y: True target value
            
        Returns:
            StepLog with all logged values
        """
        # Predict
        y_hat = self.predict(x)
        
        # Compute loss and gradient
        loss_val, grad = self.loss.loss_and_gradient(y_hat, y, x)
        residual = y_hat - y
        grad_norm = float(np.linalg.norm(grad))
        
        # Get learning rate (before update)
        eta = self.get_learning_rate()
        
        # Update internal state (may modify learning rate for next step)
        extra = self.update_state(x, y, y_hat, grad, loss_val)
        
        # Update weights: w_{t+1} = Proj(w_t - eta * grad)
        self.predictor.update(-eta * grad)
        
        # Increment time
        self.t += 1
        
        # Create log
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
    
    def reset(self) -> None:
        """Reset learner to initial state."""
        self.predictor.reset()
        self.t = 0
        self._reset_state()
    
    def _reset_state(self) -> None:
        """Reset algorithm-specific state. Override in subclasses."""
        pass
    
    def get_weights(self) -> np.ndarray:
        """Get current weights."""
        return self.predictor.w.copy()
    
    def set_weights(self, w: np.ndarray) -> None:
        """Set weights."""
        self.predictor.set_weights(w)


def create_learner(
    learner_type: str,
    d: int,
    loss: Loss,
    constraint_radius: float = 10.0,
    **kwargs
) -> OnlineLearner:
    """
    Factory function for creating online learners.
    
    Args:
        learner_type: Type of learner ("ogd", "adagrad", "rmsprop", "va_omd", "vs_adagrad")
        d: Feature dimension
        loss: Loss function
        constraint_radius: L2 ball radius
        **kwargs: Algorithm-specific parameters
        
    Returns:
        OnlineLearner instance
    """
    from vaol.online.ogd import OGD
    from vaol.online.adagrad import AdaGrad
    from vaol.online.rmsprop import RMSProp
    from vaol.online.va_omd import VAOMD
    from vaol.online.vs_adagrad import VSAdaGrad
    
    learners = {
        'ogd': OGD,
        'adagrad': AdaGrad,
        'rmsprop': RMSProp,
        'va_omd': VAOMD,
        'vs_adagrad': VSAdaGrad,
    }
    
    if learner_type not in learners:
        raise ValueError(
            f"Unknown learner type: {learner_type}. Options: {list(learners.keys())}"
        )
    
    return learners[learner_type](
        d=d,
        loss=loss,
        constraint_radius=constraint_radius,
        **kwargs
    )
