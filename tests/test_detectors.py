"""
Tests for drift detectors.
"""

import numpy as np
import pytest

from vaol.online.detectors import PageHinkley, CUSUM, create_detector


class TestPageHinkley:
    """Tests for Page-Hinkley drift detector."""
    
    def test_no_drift_stable_signal(self):
        """Detector should not fire on stable signal."""
        detector = PageHinkley(threshold=50.0, warmup=20)
        
        # Stable signal around 0
        np.random.seed(42)
        for _ in range(100):
            value = np.random.randn() * 0.1
            drift = detector.update(value)
        
        assert not drift, "Should not detect drift on stable signal"
        assert detector.n_restarts if hasattr(detector, 'n_restarts') else True
    
    def test_drift_on_mean_shift(self):
        """Detector should trigger on mean shift (decrease).
        
        Note: Page-Hinkley detects when values drop below historical mean.
        U accumulates (value - running_mean - delta), M tracks max(U).
        Drift fires when M - U > threshold, i.e., U dropped significantly.
        """
        detector = PageHinkley(threshold=5.0, delta=0.005, warmup=30)
        
        np.random.seed(42)
        drift_detected = False
        
        # Stable period at mean ~5
        for _ in range(50):
            value = 5.0 + np.random.randn() * 0.1
            detector.update(value)
        
        # Mean shift DOWN - values now around 0 (drop from 5 to 0)
        for _ in range(150):
            value = np.random.randn() * 0.1  # Mean ~0
            if detector.update(value):
                drift_detected = True
                break
        
        assert drift_detected, "Should detect drift after mean decreases"
    
    def test_warmup_period(self):
        """Detector should not fire during warmup."""
        detector = PageHinkley(threshold=1.0, warmup=50)  # Very low threshold
        
        # Large values that would trigger detection after warmup
        for i in range(40):  # Still in warmup
            drift = detector.update(100.0)
            assert not drift, f"Should not fire during warmup (step {i})"
    
    def test_reset(self):
        """Test detector reset functionality."""
        detector = PageHinkley(threshold=50.0, warmup=10)
        
        # Feed some values
        for _ in range(20):
            detector.update(1.0)
        
        old_n = detector.n
        detector.reset()
        
        assert detector.n == 0, "Counter should reset to 0"
        assert detector.U == 0.0, "U should reset to 0"
        assert detector.M == 0.0, "M should reset to 0"
    
    def test_get_state(self):
        """Test state retrieval."""
        detector = PageHinkley(threshold=50.0, warmup=10)
        
        for _ in range(15):
            detector.update(1.0)
        
        state = detector.get_state()
        
        assert 'n' in state
        assert 'U' in state
        assert 'M' in state
        assert 'statistic' in state
        assert state['n'] == 15


class TestCUSUM:
    """Tests for CUSUM drift detector."""
    
    def test_no_drift_stable_signal(self):
        """Detector should not fire on stable signal."""
        detector = CUSUM(threshold=50.0, warmup=30)
        
        np.random.seed(42)
        for _ in range(100):
            value = np.random.randn() * 0.1
            drift = detector.update(value)
        
        assert not drift, "Should not detect drift on stable signal"
    
    def test_drift_on_positive_shift(self):
        """Detector should fire on positive mean shift."""
        detector = CUSUM(threshold=20.0, drift_magnitude=0.5, warmup=30)
        
        np.random.seed(42)
        drift_detected = False
        
        # Warmup and stable period (mu0 estimated here)
        for _ in range(50):
            value = np.random.randn() * 0.1
            detector.update(value)
        
        # Positive shift
        for _ in range(100):
            value = np.random.randn() * 0.1 + 3.0  # Large positive shift
            if detector.update(value):
                drift_detected = True
                break
        
        assert drift_detected, "Should detect positive drift"
    
    def test_drift_on_negative_shift(self):
        """Detector should fire on negative mean shift (two-sided)."""
        detector = CUSUM(threshold=20.0, drift_magnitude=0.5, warmup=30)
        
        np.random.seed(42)
        drift_detected = False
        
        # Warmup period
        for _ in range(50):
            value = np.random.randn() * 0.1
            detector.update(value)
        
        # Negative shift
        for _ in range(100):
            value = np.random.randn() * 0.1 - 3.0  # Large negative shift
            if detector.update(value):
                drift_detected = True
                break
        
        assert drift_detected, "Should detect negative drift (two-sided)"
    
    def test_mu0_estimation(self):
        """Test that mu0 is estimated from warmup period."""
        detector = CUSUM(threshold=50.0, warmup=30, mu0=None)
        
        # Feed values with mean around 5
        for _ in range(30):
            detector.update(5.0 + np.random.randn() * 0.1)
        
        assert detector.mu0 is not None, "mu0 should be estimated"
        assert abs(detector.mu0 - 5.0) < 0.5, "mu0 should be close to 5.0"
    
    def test_mu0_provided(self):
        """Test with pre-specified mu0."""
        detector = CUSUM(threshold=50.0, warmup=30, mu0=0.0)
        
        # Immediately starts comparing to mu0=0
        for _ in range(50):
            detector.update(0.1)
        
        assert detector.mu0 == 0.0, "mu0 should remain as provided"


class TestCreateDetector:
    """Tests for detector factory function."""
    
    def test_create_page_hinkley(self):
        """Test creating Page-Hinkley detector."""
        detector = create_detector(
            detector_type="page_hinkley",
            threshold=100.0,
            warmup=50
        )
        
        assert isinstance(detector, PageHinkley)
        assert detector.threshold == 100.0
        assert detector.warmup == 50
    
    def test_create_cusum(self):
        """Test creating CUSUM detector."""
        detector = create_detector(
            detector_type="cusum",
            threshold=75.0,
            warmup=25
        )
        
        assert isinstance(detector, CUSUM)
        assert detector.threshold == 75.0
        assert detector.warmup == 25
    
    def test_invalid_type_raises(self):
        """Test that invalid type raises ValueError."""
        with pytest.raises(ValueError):
            create_detector(detector_type="invalid_detector")


class TestDetectorOnConstructedSequence:
    """Tests on sequences with known changepoints."""
    
    def test_page_hinkley_known_changepoint(self):
        """Page-Hinkley should detect change in constructed sequence.
        
        PH detects mean DECREASE: when values drop below running mean.
        """
        detector = PageHinkley(threshold=3.0, delta=0.001, warmup=20)
        
        # Construct sequence: stable at 10, then DROP to 0 at t=50
        changepoint = 50
        detection_time = None
        
        for t in range(200):
            if t < changepoint:
                value = 10.0  # High stable value
            else:
                value = 0.0  # Drop to 0
            
            if detector.update(value):
                detection_time = t
                break
        
        assert detection_time is not None, "Should detect the changepoint"
        assert detection_time >= changepoint, "Detection should happen at or after changepoint"
        assert detection_time < changepoint + 50, "Detection should happen reasonably soon"
    
    def test_cusum_known_changepoint(self):
        """CUSUM should detect change in constructed sequence."""
        detector = CUSUM(threshold=15.0, drift_magnitude=0.5, warmup=20, mu0=0.0)
        
        changepoint = 50
        detection_time = None
        
        for t in range(150):
            if t < changepoint:
                value = 0.0
            else:
                value = 3.0  # Clear shift
            
            if detector.update(value):
                detection_time = t
                break
        
        assert detection_time is not None, "Should detect the changepoint"
        assert detection_time > changepoint, "Detection should happen after changepoint"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
