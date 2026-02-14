"""
Square loss (L2 loss) implementation.
"""

from typing import Tuple

import numpy as np

from vaol.losses.base import Loss


class SquareLoss(Loss):
    """
    Square loss: l(y_hat, y) = (y_hat - y)^2
    
    Gradient w.r.t. weights: 2 * (y_hat - y) * x
    """
    
    @property
    def name(self) -> str:
        return "square"
    
    def __call__(self, y_hat: float, y: float) -> float:
        """
        Compute square loss.
        
        Args:
            y_hat: Predicted value
            y: True value
            
        Returns:
            (y_hat - y)^2
        """
        residual = y_hat - y
        return residual * residual
    
    def gradient(self, y_hat: float, y: float, x: np.ndarray) -> np.ndarray:
        """
        Compute gradient of square loss.
        
        dl/dw = 2 * (y_hat - y) * x
        
        Args:
            y_hat: Predicted value
            y: True value
            x: Feature vector
            
        Returns:
            Gradient vector
        """
        residual = y_hat - y
        return 2.0 * residual * x
    
    def loss_and_gradient(
        self, 
        y_hat: float, 
        y: float, 
        x: np.ndarray
    ) -> Tuple[float, np.ndarray]:
        """
        Compute loss and gradient together.
        
        Args:
            y_hat: Predicted value
            y: True value
            x: Feature vector
            
        Returns:
            Tuple of (loss, gradient)
        """
        residual = y_hat - y
        loss = residual * residual
        grad = 2.0 * residual * x
        return loss, grad
    
    def residual(self, y_hat: float, y: float) -> float:
        """
        Compute residual.
        
        Args:
            y_hat: Predicted value
            y: True value
            
        Returns:
            y_hat - y
        """
        return y_hat - y
