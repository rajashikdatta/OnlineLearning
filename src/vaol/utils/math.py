"""
Mathematical utilities for online learning.
"""

import numpy as np
from typing import Optional


def project_l2_ball(
    w: np.ndarray,
    radius: float,
    center: Optional[np.ndarray] = None
) -> np.ndarray:
    """
    Project vector onto L2 ball.
    
    Args:
        w: Vector to project
        radius: Radius of L2 ball
        center: Center of ball (default: origin)
        
    Returns:
        Projected vector
    """
    if center is not None:
        w = w - center
    
    norm = np.linalg.norm(w)
    if norm > radius:
        w = w * (radius / norm)
    
    if center is not None:
        w = w + center
    
    return w


def safe_sqrt(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """
    Compute sqrt with numerical stability.
    
    Args:
        x: Input array
        eps: Small constant for stability
        
    Returns:
        sqrt(x + eps)
    """
    return np.sqrt(np.maximum(x, 0) + eps)


def safe_divide(
    numerator: np.ndarray,
    denominator: np.ndarray,
    eps: float = 1e-8
) -> np.ndarray:
    """
    Safe element-wise division.
    
    Args:
        numerator: Numerator array
        denominator: Denominator array
        eps: Small constant to prevent division by zero
        
    Returns:
        numerator / (denominator + eps)
    """
    return numerator / (np.abs(denominator) + eps)


def exponential_moving_average(
    current: float,
    new_value: float,
    alpha: float
) -> float:
    """
    Compute exponential moving average update.
    
    EMA_t = alpha * EMA_{t-1} + (1 - alpha) * value_t
    
    Args:
        current: Current EMA value
        new_value: New observation
        alpha: Decay factor (higher = more memory)
        
    Returns:
        Updated EMA value
    """
    return alpha * current + (1 - alpha) * new_value


def compute_gradient_norm(grad: np.ndarray) -> float:
    """
    Compute L2 norm of gradient.
    
    Args:
        grad: Gradient vector
        
    Returns:
        L2 norm
    """
    return float(np.linalg.norm(grad))


def clip_gradient(
    grad: np.ndarray,
    max_norm: float
) -> np.ndarray:
    """
    Clip gradient by norm.
    
    Args:
        grad: Gradient vector
        max_norm: Maximum allowed norm
        
    Returns:
        Clipped gradient
    """
    norm = np.linalg.norm(grad)
    if norm > max_norm:
        grad = grad * (max_norm / norm)
    return grad


def stable_softmax(x: np.ndarray) -> np.ndarray:
    """
    Compute softmax with numerical stability.
    
    Args:
        x: Input array
        
    Returns:
        Softmax probabilities
    """
    x_max = np.max(x)
    exp_x = np.exp(x - x_max)
    return exp_x / np.sum(exp_x)


def check_finite(x: np.ndarray, name: str = "array") -> None:
    """
    Check if array contains only finite values.
    
    Args:
        x: Array to check
        name: Name for error message
        
    Raises:
        ValueError if array contains non-finite values
    """
    if not np.all(np.isfinite(x)):
        n_inf = np.sum(np.isinf(x))
        n_nan = np.sum(np.isnan(x))
        raise ValueError(
            f"{name} contains non-finite values: {n_inf} inf, {n_nan} nan"
        )
