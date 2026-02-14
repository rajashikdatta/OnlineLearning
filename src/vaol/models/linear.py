"""
Linear prediction models.
"""

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from vaol.utils.math import project_l2_ball


@dataclass
class LinearPredictor:
    """
    Linear predictor with L2 ball constraint.
    
    Predicts y_hat = <w, x>
    Weights constrained to ||w|| <= radius
    
    Attributes:
        d: Feature dimension
        radius: L2 ball constraint radius
        w: Weight vector
    """
    d: int
    radius: float = 10.0
    w: np.ndarray = field(default=None, repr=False)
    
    def __post_init__(self):
        """Initialize weights."""
        if self.w is None:
            self.w = np.zeros(self.d)
        else:
            self.w = np.array(self.w)
            self._project()
    
    def predict(self, x: np.ndarray) -> float:
        """
        Make prediction.
        
        Args:
            x: Feature vector, shape (d,)
            
        Returns:
            Predicted value
        """
        return float(np.dot(self.w, x))
    
    def predict_batch(self, X: np.ndarray) -> np.ndarray:
        """
        Make predictions for batch.
        
        Args:
            X: Feature matrix, shape (n, d)
            
        Returns:
            Predictions, shape (n,)
        """
        return X @ self.w
    
    def update(self, direction: np.ndarray) -> None:
        """
        Update weights by adding direction (pre-projection).
        
        Args:
            direction: Update direction, shape (d,)
        """
        self.w = self.w + direction
        self._project()
    
    def set_weights(self, w: np.ndarray) -> None:
        """
        Set weights directly.
        
        Args:
            w: New weights
        """
        self.w = np.array(w)
        self._project()
    
    def _project(self) -> None:
        """Project weights onto L2 ball."""
        self.w = project_l2_ball(self.w, self.radius)
    
    def reset(self) -> None:
        """Reset weights to zero."""
        self.w = np.zeros(self.d)
    
    def copy(self) -> "LinearPredictor":
        """Create a copy of this predictor."""
        return LinearPredictor(
            d=self.d,
            radius=self.radius,
            w=self.w.copy()
        )
    
    @property
    def norm(self) -> float:
        """L2 norm of weights."""
        return float(np.linalg.norm(self.w))


class RidgePredictor:
    """
    Ridge regression predictor for oracle/comparison.
    
    Fits w = (X'X + lambda*I)^{-1} X'y
    """
    
    def __init__(self, d: int, ridge_alpha: float = 0.01):
        """
        Initialize predictor.
        
        Args:
            d: Feature dimension
            ridge_alpha: Ridge regularization parameter
        """
        self.d = d
        self.ridge_alpha = ridge_alpha
        self.w = np.zeros(d)
        self._XtX: Optional[np.ndarray] = None
        self._Xty: Optional[np.ndarray] = None
    
    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        """
        Fit ridge regression.
        
        Args:
            X: Feature matrix, shape (n, d)
            y: Target values, shape (n,)
        """
        n, d = X.shape
        
        # Normal equations with regularization
        XtX = X.T @ X + self.ridge_alpha * np.eye(d)
        Xty = X.T @ y
        
        try:
            self.w = np.linalg.solve(XtX, Xty)
        except np.linalg.LinAlgError:
            # Fallback to pseudoinverse
            self.w = np.linalg.lstsq(XtX, Xty, rcond=None)[0]
    
    def predict(self, x: np.ndarray) -> float:
        """
        Make prediction.
        
        Args:
            x: Feature vector
            
        Returns:
            Predicted value
        """
        return float(np.dot(self.w, x))
    
    def predict_batch(self, X: np.ndarray) -> np.ndarray:
        """
        Make predictions for batch.
        
        Args:
            X: Feature matrix
            
        Returns:
            Predictions
        """
        return X @ self.w
