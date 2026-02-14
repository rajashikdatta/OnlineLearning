"""
Base class for loss functions.
"""

from abc import ABC, abstractmethod
from typing import Tuple

import numpy as np


class Loss(ABC):
    """
    Abstract base class for convex loss functions.
    
    Loss is computed as l(y_hat, y) where y_hat = <w, x>
    """
    
    @abstractmethod
    def __call__(self, y_hat: float, y: float) -> float:
        """
        Compute loss value.
        
        Args:
            y_hat: Predicted value
            y: True value
            
        Returns:
            Loss value
        """
        pass
    
    @abstractmethod
    def gradient(self, y_hat: float, y: float, x: np.ndarray) -> np.ndarray:
        """
        Compute gradient with respect to weights.
        
        Using chain rule: dl/dw = dl/dy_hat * dy_hat/dw = dl/dy_hat * x
        
        Args:
            y_hat: Predicted value
            y: True value
            x: Feature vector
            
        Returns:
            Gradient vector, same shape as x
        """
        pass
    
    def loss_and_gradient(
        self, 
        y_hat: float, 
        y: float, 
        x: np.ndarray
    ) -> Tuple[float, np.ndarray]:
        """
        Compute loss and gradient together (for efficiency).
        
        Args:
            y_hat: Predicted value
            y: True value
            x: Feature vector
            
        Returns:
            Tuple of (loss, gradient)
        """
        return self(y_hat, y), self.gradient(y_hat, y, x)
    
    @property
    @abstractmethod
    def name(self) -> str:
        """Name of the loss function."""
        pass


def create_loss(loss_type: str, **kwargs) -> Loss:
    """
    Factory function for creating loss functions.
    
    Args:
        loss_type: Type of loss ("square" or "huber")
        **kwargs: Additional arguments for the loss
        
    Returns:
        Loss instance
    """
    from vaol.losses.square import SquareLoss
    from vaol.losses.huber import HuberLoss
    
    losses = {
        'square': SquareLoss,
        'huber': HuberLoss,
    }
    
    if loss_type not in losses:
        raise ValueError(f"Unknown loss type: {loss_type}. Options: {list(losses.keys())}")
    
    # Filter kwargs based on loss type
    if loss_type == 'square':
        return SquareLoss()
    else:
        return losses[loss_type](**kwargs)
