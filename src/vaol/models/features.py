"""
Feature extraction for time series forecasting.
"""

from dataclasses import dataclass
from typing import List, Optional

import numpy as np


@dataclass
class FeatureExtractor:
    """
    Feature extractor for time series prediction.
    
    Creates lag features from a time series buffer.
    
    Attributes:
        p: Number of lags
        include_intercept: Whether to include bias term
    """
    p: int
    include_intercept: bool = True
    
    @property
    def d(self) -> int:
        """Feature dimension."""
        return self.p + (1 if self.include_intercept else 0)
    
    def extract(self, buffer: np.ndarray) -> np.ndarray:
        """
        Extract features from buffer.
        
        Args:
            buffer: Array of at least p recent values, most recent last
                   i.e., [y_{t-p}, ..., y_{t-2}, y_{t-1}]
            
        Returns:
            Feature vector [y_{t-1}, y_{t-2}, ..., y_{t-p}, 1]
        """
        if len(buffer) < self.p:
            raise ValueError(f"Buffer too short: {len(buffer)} < p={self.p}")
        
        # Take last p values and reverse (most recent first)
        features = buffer[-self.p:][::-1].copy()
        
        if self.include_intercept:
            features = np.append(features, 1.0)
        
        return features
    
    def extract_batch(self, y: np.ndarray) -> np.ndarray:
        """
        Extract features for entire time series.
        
        Args:
            y: Time series, shape (T,)
            
        Returns:
            Feature matrix, shape (T-p, d)
        """
        T = len(y)
        n_samples = T - self.p
        
        if n_samples <= 0:
            raise ValueError(f"Series too short: T={T}, p={self.p}")
        
        X = np.zeros((n_samples, self.d))
        
        for t in range(n_samples):
            buffer = y[t:t+self.p]
            X[t] = self.extract(buffer)
        
        return X


def create_features(
    y: np.ndarray,
    p: int,
    include_intercept: bool = True
) -> np.ndarray:
    """
    Create lag features from time series.
    
    Convenience function wrapping FeatureExtractor.
    
    Args:
        y: Time series, shape (T,)
        p: Number of lags
        include_intercept: Whether to include bias
        
    Returns:
        Feature matrix, shape (T-p, p+1) or (T-p, p)
    """
    extractor = FeatureExtractor(p=p, include_intercept=include_intercept)
    return extractor.extract_batch(y)


class OnlineFeatureBuffer:
    """
    Online buffer for streaming feature extraction.
    
    Maintains a sliding window of recent observations for feature extraction.
    """
    
    def __init__(self, p: int, include_intercept: bool = True):
        """
        Initialize buffer.
        
        Args:
            p: Number of lags
            include_intercept: Whether to include bias
        """
        self.p = p
        self.include_intercept = include_intercept
        self.buffer: List[float] = []
        self.extractor = FeatureExtractor(p=p, include_intercept=include_intercept)
    
    @property
    def d(self) -> int:
        """Feature dimension."""
        return self.extractor.d
    
    def is_ready(self) -> bool:
        """Check if buffer has enough data for feature extraction."""
        return len(self.buffer) >= self.p
    
    def update(self, y: float) -> None:
        """
        Add new observation to buffer.
        
        Args:
            y: New observation
        """
        self.buffer.append(y)
        # Keep only necessary history
        if len(self.buffer) > self.p:
            self.buffer.pop(0)
    
    def get_features(self) -> Optional[np.ndarray]:
        """
        Get current features.
        
        Returns:
            Feature vector or None if buffer not ready
        """
        if not self.is_ready():
            return None
        return self.extractor.extract(np.array(self.buffer))
    
    def reset(self) -> None:
        """Clear buffer."""
        self.buffer = []
