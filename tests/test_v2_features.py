"""
Test V2 features: discounted accumulator and learning rate clipping.
"""

import numpy as np
import pytest

from vaol.losses.square import SquareLoss
from vaol.online.va_omd import VAOMD
from vaol.online.adagrad import AdaGrad
from vaol.online.rmsprop import RMSProp


def test_va_omd_discounted_accumulator():
    """Test that VA-OMD uses discounted accumulator S_t = rho * S_{t-1} + s_t."""
    d = 3
    loss = SquareLoss()
    learner = VAOMD(
        d=d,
        loss=loss,
        constraint_radius=10.0,
        eta0=0.1,
        alpha=0.1,
        rho=0.9,  # Test with rho=0.9
        eps=1e-8
    )
    
    # Initial state
    assert learner.S == 0.0
    
    # First step
    x1 = np.array([1.0, 0.0, 0.0])
    y1 = 2.0
    learner.step(x1, y1)
    
    # S should be updated: S_1 = rho * 0 + s_1 = s_1
    first_S = learner.S
    assert first_S > 0, "S should be positive after first step"
    
    # Second step with same input
    learner.step(x1, y1)
    second_S = learner.S
    
    # S should be: S_2 = rho * S_1 + s_2
    # Since s_2 should be similar to s_1, we expect S_2 < 2*S_1 due to discounting
    assert second_S < 2 * first_S, "Discounted accumulator should prevent linear growth"
    assert second_S > first_S * learner.rho, "S should grow with new volatility"


def test_va_omd_learning_rate_clipping():
    """Test that VA-OMD clips learning rates between eta_min and eta_max."""
    d = 3
    loss = SquareLoss()
    eta0 = 0.1
    eta_min = 0.001
    eta_max = 0.05
    
    learner = VAOMD(
        d=d,
        loss=loss,
        constraint_radius=10.0,
        eta0=eta0,
        alpha=0.1,
        rho=0.995,
        eps=1e-8,
        eta_min=eta_min,
        eta_max=eta_max
    )
    
    # Run several steps to accumulate volatility
    x = np.array([1.0, 0.5, 0.2])
    y = 2.0
    
    for _ in range(50):
        learner.step(x, y)
        eta = learner.get_learning_rate()
        
        # Check clipping bounds
        assert eta >= eta_min, f"Learning rate {eta} below minimum {eta_min}"
        assert eta <= eta_max, f"Learning rate {eta} above maximum {eta_max}"


def test_adagrad_learning_rate_clipping():
    """Test that AdaGrad clips learning rates between eta_min and eta_max."""
    d = 3
    loss = SquareLoss()
    eta0 = 0.5
    eta_min = 0.001
    eta_max = 0.1
    
    learner = AdaGrad(
        d=d,
        loss=loss,
        constraint_radius=10.0,
        eta0=eta0,
        eps=1e-8,
        eta_min=eta_min,
        eta_max=eta_max
    )
    
    # Run several steps
    x = np.array([1.0, 0.5, 0.2])
    y = 2.0
    
    for _ in range(50):
        learner.step(x, y)
        eta = learner.get_learning_rate()
        
        # Get eta for first coordinate (should be worst case)
        if hasattr(eta, '__len__'):
            eta_min_coord = np.min(eta)
            eta_max_coord = np.max(eta)
        else:
            eta_min_coord = eta_max_coord = eta
        
        assert eta_min_coord >= eta_min, f"Learning rate {eta_min_coord} below minimum {eta_min}"
        assert eta_max_coord <= eta_max, f"Learning rate {eta_max_coord} above maximum {eta_max}"


def test_rmsprop_learning_rate_clipping():
    """Test that RMSProp clips learning rates between eta_min and eta_max."""
    d = 3
    loss = SquareLoss()
    eta0 = 0.1
    eta_min = 0.001
    eta_max = 0.05
    
    learner = RMSProp(
        d=d,
        loss=loss,
        constraint_radius=10.0,
        eta0=eta0,
        beta=0.9,
        eps=1e-8,
        eta_min=eta_min,
        eta_max=eta_max
    )
    
    # Run several steps
    x = np.array([1.0, 0.5, 0.2])
    y = 2.0
    
    for _ in range(50):
        learner.step(x, y)
        eta = learner.get_learning_rate()
        
        # Get eta for first coordinate
        if hasattr(eta, '__len__'):
            eta_min_coord = np.min(eta)
            eta_max_coord = np.max(eta)
        else:
            eta_min_coord = eta_max_coord = eta
        
        assert eta_min_coord >= eta_min, f"Learning rate {eta_min_coord} below minimum {eta_min}"
        assert eta_max_coord <= eta_max, f"Learning rate {eta_max_coord} above maximum {eta_max}"


def test_restart_wrapper_tracks_detections():
    """Test that RestartWrapper records detection times."""
    from vaol.online.restart import RestartWrapper
    from vaol.online.ogd import OGD
    
    d = 3
    loss = SquareLoss()
    base_learner = OGD(d=d, loss=loss, constraint_radius=10.0, eta=0.1)
    
    wrapper = RestartWrapper(
        learner=base_learner,
        detector_type="page_hinkley",
        detector_threshold=10.0,  # Low threshold to trigger easily
        detector_warmup=5,
        signal="loss",
        reset_weights=False
    )
    
    # Run steps with high losses to trigger detector
    x = np.array([1.0, 0.0, 0.0])
    
    # First few steps - warmup
    for _ in range(5):
        wrapper.step(x, 10.0)  # High loss
    
    # Now run with varying losses to trigger detection
    for t in range(20):
        y = 10.0 if t % 5 == 0 else 1.0
        wrapper.step(x, y)
    
    # Check that detection_times list exists and has been populated if drift occurred
    assert hasattr(wrapper, 'detection_times'), "RestartWrapper should have detection_times attribute"
    assert isinstance(wrapper.detection_times, list), "detection_times should be a list"
    
    # If restarts occurred, detection_times should not be empty
    if wrapper.n_restarts > 0:
        assert len(wrapper.detection_times) == wrapper.n_restarts, \
            f"Number of detection_times ({len(wrapper.detection_times)}) should match n_restarts ({wrapper.n_restarts})"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
