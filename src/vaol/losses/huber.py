"""
Huber loss implementation.
"""

from typing import Tuple

import numpy as np

from vaol.losses.base import Loss


class HuberLoss(Loss):
    """
    Huber loss: smooth approximation that is less sensitive to outliers.
    
    l(y_hat, y) = 
        0.5 * r^2              if |r| <= delta
        delta * (|r| - 0.5*delta)  otherwise
        
    where r = y_hat - y
    
    Gradient:
        r                      if |r| <= delta
        delta * sign(r)        otherwise
    """
    
    def __init__(self, delta: float = 1.0):
        """
        Initialize Huber loss.
        
        Args:
            delta: Threshold for switching from quadratic to linear
        """
        self.delta = delta
    
    @property
    def name(self) -> str:
        return f"huber_delta{self.delta}"
    
    def __call__(self, y_hat: float, y: float) -> float:
        """
        Compute Huber loss.
        
        Args:
            y_hat: Predicted value
            y: True value
            
        Returns:
            Huber loss value
        """
        r = y_hat - y
        abs_r = abs(r)
        
        if abs_r <= self.delta:
            return 0.5 * r * r
        else:
            return self.delta * (abs_r - 0.5 * self.delta)
    
    def gradient(self, y_hat: float, y: float, x: np.ndarray) -> np.ndarray:
        """
        Compute gradient of Huber loss.
        
        Args:
            y_hat: Predicted value
            y: True value
            x: Feature vector
            
        Returns:
            Gradient vector
        """
        r = y_hat - y
        abs_r = abs(r)
        
        if abs_r <= self.delta:
            # Quadratic region: gradient is r
            return r * x
        else:
            # Linear region: gradient is delta * sign(r)
            return self.delta * np.sign(r) * x
    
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
        r = y_hat - y
        abs_r = abs(r)
        
        if abs_r <= self.delta:
            loss = 0.5 * r * r
            grad = r * x
        else:
            loss = self.delta * (abs_r - 0.5 * self.delta)
            grad = self.delta * np.sign(r) * x
        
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
