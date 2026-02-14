"""
Drift detection algorithms.
"""

from abc import ABC, abstractmethod
from typing import Optional, Tuple


class DriftDetector(ABC):
    """
    Abstract base class for drift detection.
    
    Monitors a signal (e.g., residuals, losses) and detects when
    the underlying distribution appears to have changed.
    
    V4: Added gated restarts with persistence and cooldown to reduce false alarms.
    """
    
    def __init__(
        self,
        threshold: float,
        warmup: int = 30,
        persistence: int = 5,
        cooldown: int = 200
    ):
        """
        Initialize detector.
        
        Args:
            threshold: Detection threshold
            warmup: Number of initial samples before detection can fire
            persistence: Require statistic > threshold for L consecutive steps
            cooldown: Ignore triggers for this many steps after a detection
        """
        self.threshold = threshold
        self.warmup = warmup
        self.persistence = persistence
        self.cooldown = cooldown
        self.n = 0
        self._drift_detected = False
        
        # Gating state
        self.consecutive_exceed = 0
        self.cooldown_remaining = 0
    
    @abstractmethod
    def update(self, value: float) -> bool:
        """
        Update detector with new observation.
        
        Args:
            value: New observation (residual or loss)
            
        Returns:
            True if drift detected, False otherwise
        """
        pass
    
    @abstractmethod
    def reset(self) -> None:
        """Reset detector state."""
        pass
    
    @abstractmethod
    def reset_statistics(self) -> None:
        """
        Reset detector statistics but preserve gating state (cooldown).
        Used when drift is detected and we want to start fresh detection
        but maintain cooldown to avoid immediate re-detection.
        """
        pass
    
    @property
    def drift_detected(self) -> bool:
        """Whether drift was detected in last update."""
        return self._drift_detected
    
    @abstractmethod
    def get_state(self) -> dict:
        """Get current detector state for logging."""
        pass
    
    def _check_gated_detection(self, statistic_exceeds: bool) -> bool:
        """
        Apply persistence and cooldown gates to detection.
        
        Args:
            statistic_exceeds: Whether raw statistic exceeds threshold
            
        Returns:
            True if gated detection fires
        """
        # Decrement cooldown if active
        if self.cooldown_remaining > 0:
            self.cooldown_remaining -= 1
            self.consecutive_exceed = 0
            return False
        
        # Update persistence counter
        if statistic_exceeds:
            self.consecutive_exceed += 1
        else:
            self.consecutive_exceed = 0
        
        # Fire if persistence threshold met
        if self.consecutive_exceed >= self.persistence:
            self.consecutive_exceed = 0
            self.cooldown_remaining = self.cooldown
            return True
        
        return False


class PageHinkley(DriftDetector):
    """
    Page-Hinkley test for drift detection.
    
    Monitors cumulative sum of deviations from running mean.
    Detects when sum exceeds threshold.
    
    Algorithm:
        m_t = (1/t) * sum_{i=1}^t x_i  (running mean)
        U_t = sum_{i=1}^t (x_i - m_t - delta)
        M_t = max_{i<=t} U_i
        
    Drift detected when: M_t - U_t > threshold
    
    V4: Added persistence and cooldown gates.
    
    References:
        Page, E. S. (1954). "Continuous inspection schemes."
    """
    
    def __init__(
        self,
        threshold: float = 50.0,
        delta: float = 0.005,
        warmup: int = 30,
        persistence: int = 5,
        cooldown: int = 200
    ):
        """
        Initialize Page-Hinkley detector.
        
        Args:
            threshold: Detection threshold (lambda in paper)
            delta: Minimum magnitude of change to detect
            warmup: Warmup period
            persistence: Consecutive steps above threshold to trigger
            cooldown: Steps to wait after trigger before next detection
        """
        super().__init__(
            threshold=threshold,
            warmup=warmup,
            persistence=persistence,
            cooldown=cooldown
        )
        self.delta = delta
        
        # State variables
        self.sum_x = 0.0
        self.U = 0.0
        self.M = 0.0
    
    def update(self, value: float) -> bool:
        """
        Update with new observation.
        
        Args:
            value: New observation
            
        Returns:
            True if drift detected
        """
        self.n += 1
        
        # Update running sum and mean
        self.sum_x += value
        mean = self.sum_x / self.n
        
        # Update cumulative sum
        self.U += value - mean - self.delta
        
        # Update maximum
        if self.U > self.M:
            self.M = self.U
        
        # Check for drift with gating
        self._drift_detected = False
        if self.n > self.warmup:
            statistic_exceeds = (self.M - self.U) > self.threshold
            self._drift_detected = self._check_gated_detection(statistic_exceeds)
        
        return self._drift_detected
    
    def reset(self) -> None:
        """Reset detector state completely."""
        self.n = 0
        self.sum_x = 0.0
        self.U = 0.0
        self.M = 0.0
        self._drift_detected = False
        self.consecutive_exceed = 0
        self.cooldown_remaining = 0
    
    def reset_statistics(self) -> None:
        """Reset statistics but preserve gating state (cooldown)."""
        self.n = 0
        self.sum_x = 0.0
        self.U = 0.0
        self.M = 0.0
        self._drift_detected = False
        self.consecutive_exceed = 0
        # Keep cooldown_remaining!
    
    def get_state(self) -> dict:
        """Get current state."""
        return {
            'n': self.n,
            'U': self.U,
            'M': self.M,
            'statistic': self.M - self.U,
            'consecutive_exceed': self.consecutive_exceed,
            'cooldown_remaining': self.cooldown_remaining
        }


class CUSUM(DriftDetector):
    """
    Two-sided CUSUM (Cumulative Sum) test for drift detection.
    
    Maintains two statistics tracking positive and negative shifts.
    
    Algorithm:
        S_pos = max(0, S_pos + x_t - mu0 - k)
        S_neg = min(0, S_neg + x_t - mu0 + k)
        
    Drift detected when: S_pos > h or -S_neg > h
    
    References:
        Page, E. S. (1961). "Cumulative sum charts."
    """
    
    def __init__(
        self,
        threshold: float = 50.0,
        drift_magnitude: float = 0.5,
        warmup: int = 30,
        mu0: Optional[float] = None,
        persistence: int = 5,
        cooldown: int = 200
    ):
        """
        Initialize CUSUM detector.
        
        Args:
            threshold: Detection threshold (h)
            drift_magnitude: Expected magnitude of shift (k)
            warmup: Warmup period (also used to estimate mu0 if not provided)
            mu0: Reference mean. If None, estimated from warmup period.
            persistence: Consecutive steps above threshold to trigger
            cooldown: Steps to wait after trigger before next detection
        """
        super().__init__(
            threshold=threshold,
            warmup=warmup,
            persistence=persistence,
            cooldown=cooldown
        )
        self.k = drift_magnitude
        self.mu0 = mu0
        
        # State variables
        self.S_pos = 0.0
        self.S_neg = 0.0
        
        # For estimating mu0 if not provided
        self._warmup_values = []
        self._mu0_estimated = mu0 is not None
    
    def update(self, value: float) -> bool:
        """
        Update with new observation.
        
        Args:
            value: New observation
            
        Returns:
            True if drift detected
        """
        self.n += 1
        
        # During warmup, estimate mu0 if not provided
        if not self._mu0_estimated:
            self._warmup_values.append(value)
            if self.n >= self.warmup:
                self.mu0 = sum(self._warmup_values) / len(self._warmup_values)
                self._mu0_estimated = True
                self._warmup_values = []  # Clear memory
            return False
        
        # Update CUSUM statistics
        self.S_pos = max(0.0, self.S_pos + value - self.mu0 - self.k)
        self.S_neg = min(0.0, self.S_neg + value - self.mu0 + self.k)
        
        # Check for drift (two-sided) with gating
        self._drift_detected = False
        if self.n > self.warmup:
            statistic_exceeds = (self.S_pos > self.threshold) or (-self.S_neg > self.threshold)
            self._drift_detected = self._check_gated_detection(statistic_exceeds)
        
        return self._drift_detected
    
    def reset(self) -> None:
        """Reset detector state completely."""
        self.n = 0
        self.S_pos = 0.0
        self.S_neg = 0.0
        self._drift_detected = False
        self.consecutive_exceed = 0
        self.cooldown_remaining = 0
        
        # Reset mu0 estimation if it was estimated
        if self.mu0 is None or not hasattr(self, '_original_mu0'):
            self._mu0_estimated = False
            self._warmup_values = []
    
    def reset_statistics(self) -> None:
        """Reset statistics but preserve gating state (cooldown)."""
        self.n = 0
        self.S_pos = 0.0
        self.S_neg = 0.0
        self._drift_detected = False
        self.consecutive_exceed = 0
        # Keep cooldown_remaining!
        
        # Reset mu0 estimation if it was estimated
        if self.mu0 is None or not hasattr(self, '_original_mu0'):
            self._mu0_estimated = False
            self._warmup_values = []
    
    def get_state(self) -> dict:
        """Get current state."""
        return {
            'n': self.n,
            'S_pos': self.S_pos,
            'S_neg': self.S_neg,
            'mu0': self.mu0,
            'max_statistic': max(self.S_pos, -self.S_neg),
            'consecutive_exceed': self.consecutive_exceed,
            'cooldown_remaining': self.cooldown_remaining
        }


def create_detector(
    detector_type: str,
    threshold: float = 50.0,
    warmup: int = 30,
    persistence: int = 5,
    cooldown: int = 200,
    **kwargs
) -> DriftDetector:
    """
    Factory function for creating drift detectors.
    
    Args:
        detector_type: "page_hinkley" or "cusum"
        threshold: Detection threshold
        warmup: Warmup period
        persistence: Consecutive steps above threshold to trigger
        cooldown: Steps to wait after trigger
        **kwargs: Additional detector-specific arguments
        
    Returns:
        DriftDetector instance
    """
    detectors = {
        'page_hinkley': PageHinkley,
        'cusum': CUSUM,
    }
    
    if detector_type not in detectors:
        raise ValueError(
            f"Unknown detector type: {detector_type}. Options: {list(detectors.keys())}"
        )
    
    return detectors[detector_type](
        threshold=threshold,
        warmup=warmup,
        persistence=persistence,
        cooldown=cooldown,
        **kwargs
    )
