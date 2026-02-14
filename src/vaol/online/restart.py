"""
Restart wrapper for online learners with drift detection.
"""

from typing import Dict, Optional

import numpy as np

from vaol.losses.base import Loss
from vaol.online.base import OnlineLearner, StepLog
from vaol.online.detectors import DriftDetector, create_detector


class RestartWrapper(OnlineLearner):
    """
    Wrapper that adds drift-triggered restarts to any online learner.
    
    Monitors a signal (residuals or losses) with a drift detector.
    When drift is detected:
    - Resets the detector
    - Optionally resets the learner's internal state (e.g., volatility estimates)
    - Optionally resets the weights
    - Increments restart counter
    """
    
    def __init__(
        self,
        learner: OnlineLearner,
        detector: Optional[DriftDetector] = None,
        detector_type: str = "page_hinkley",
        detector_threshold: float = 50.0,
        detector_warmup: int = 30,
        persistence: int = 5,
        cooldown: int = 200,
        signal: str = "residual",
        reset_weights: bool = False,
        name: Optional[str] = None
    ):
        """
        Initialize restart wrapper.
        
        Args:
            learner: Base online learner to wrap
            detector: Pre-configured detector. If None, creates one.
            detector_type: Type of detector if creating new one
            detector_threshold: Threshold for drift detection
            detector_warmup: Warmup period for detector
            persistence: Require statistic > threshold for L consecutive steps
            cooldown: Ignore triggers for this many steps after detection
            signal: What to monitor - "residual" or "loss"
            reset_weights: Whether to reset weights on drift (default False for soft restart)
            name: Instance name
        """
        # Don't call super().__init__ - we delegate to wrapped learner
        self.learner = learner
        self.d = learner.d
        self.loss = learner.loss
        self.constraint_radius = learner.constraint_radius
        self.name = name or f"Restart_{learner.name}"
        self.predictor = learner.predictor  # Share predictor
        
        # Create detector if not provided
        if detector is not None:
            self.detector = detector
        else:
            self.detector = create_detector(
                detector_type=detector_type,
                threshold=detector_threshold,
                warmup=detector_warmup,
                persistence=persistence,
                cooldown=cooldown
            )
        
        if signal not in ["residual", "loss"]:
            raise ValueError(f"signal must be 'residual' or 'loss', got {signal}")
        
        self.signal = signal
        self.reset_weights = reset_weights
        
        # Tracking
        self.n_restarts = 0
        self.detection_times = []  # List of timesteps when drift was detected
        self.t = 0
        self._last_drift_time = -1
    
    def get_learning_rate(self) -> float:
        """Delegate to wrapped learner."""
        return self.learner.get_learning_rate()
    
    def update_state(
        self,
        x: np.ndarray,
        y: float,
        y_hat: float,
        grad: np.ndarray,
        loss_val: float
    ) -> Dict[str, float]:
        """Delegate to wrapped learner."""
        return self.learner.update_state(x, y, y_hat, grad, loss_val)
    
    def predict(self, x: np.ndarray) -> float:
        """Delegate to wrapped learner."""
        return self.learner.predict(x)
    
    def step(self, x: np.ndarray, y: float) -> StepLog:
        """
        Perform one step with drift detection.
        
        Args:
            x: Feature vector
            y: True value
            
        Returns:
            StepLog with restart information
        """
        # Run the base learner's step
        log = self.learner.step(x, y)
        
        # Update our time counter
        self.t = self.learner.t
        
        # Get signal value for drift detection
        if self.signal == "residual":
            signal_value = abs(log.residual)
        else:  # loss
            signal_value = log.loss
        
        # Check for drift
        drift = self.detector.update(signal_value)
        
        # Handle drift
        restart_occurred = False
        if drift:
            self.n_restarts += 1
            self._last_drift_time = self.t
            self.detection_times.append(self.t)  # Record detection time
            restart_occurred = True
            
            # Reset detector statistics but preserve cooldown
            self.detector.reset_statistics()
            
            # Reset learner state
            if hasattr(self.learner, 'soft_reset'):
                self.learner.soft_reset(reset_weights=self.reset_weights)
            elif self.reset_weights:
                self.learner.predictor.reset()
        
        # Add restart info to log
        log.extra['drift_detected'] = float(drift)
        log.extra['n_restarts'] = self.n_restarts
        log.extra['restart_occurred'] = float(restart_occurred)
        log.extra['cooldown_active'] = float(self.detector.cooldown_remaining > 0)
        
        # Add detector state (includes consecutive_exceed and cooldown_remaining)
        detector_state = self.detector.get_state()
        for k, v in detector_state.items():
            log.extra[f'detector_{k}'] = v
        
        return log
    
    def reset(self) -> None:
        """Reset everything."""
        self.learner.reset()
        self.detector.reset()
        self.n_restarts = 0
        self.detection_times = []
        self.t = 0
        self._last_drift_time = -1
    
    def _reset_state(self) -> None:
        """Reset state."""
        self.learner._reset_state()
        self.detector.reset()
    
    def get_weights(self) -> np.ndarray:
        """Get current weights."""
        return self.learner.get_weights()
    
    def set_weights(self, w: np.ndarray) -> None:
        """Set weights."""
        self.learner.set_weights(w)


def wrap_with_restart(
    learner: OnlineLearner,
    detector_type: str = "page_hinkley",
    detector_threshold: float = 50.0,
    detector_warmup: int = 30,
    persistence: int = 5,
    cooldown: int = 200,
    signal: str = "residual",
    reset_weights: bool = False
) -> RestartWrapper:
    """
    Convenience function to wrap a learner with drift detection.
    
    Args:
        learner: Online learner to wrap
        detector_type: Type of drift detector
        detector_threshold: Detection threshold
        detector_warmup: Warmup period
        persistence: Consecutive steps above threshold to trigger
        cooldown: Steps to wait after trigger
        signal: Signal to monitor
        reset_weights: Whether to reset weights on drift
        
    Returns:
        RestartWrapper instance
    """
    return RestartWrapper(
        learner=learner,
        detector_type=detector_type,
        detector_threshold=detector_threshold,
        detector_warmup=detector_warmup,
        persistence=persistence,
        cooldown=cooldown,
        signal=signal,
        reset_weights=reset_weights
    )
