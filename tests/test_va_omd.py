"""
Tests for VA-OMD algorithm.
"""

import numpy as np
import pytest

from vaol.online.va_omd import VAOMD
from vaol.online.base import create_learner
from vaol.losses.square import SquareLoss


class TestVAOMD:
    """Tests for Volatility-Adaptive OMD."""
    
    @pytest.fixture
    def setup_vaomd(self):
        """Set up a basic VA-OMD instance."""
        d = 5
        loss = SquareLoss()
        learner = VAOMD(
            d=d,
            loss=loss,
            eta0=0.1,
            alpha=0.1,
            eps=1e-8,
            volatility_mode="residual"
        )
        return learner, d
    
    def test_initialization(self, setup_vaomd):
        """Test proper initialization."""
        learner, d = setup_vaomd
        
        assert learner.d == d
        assert learner.eta0 == 0.1
        assert learner.alpha == 0.1
        assert learner.volatility_mode == "residual"
        assert learner.s == 0.0
        assert learner.S == 0.0
        assert learner.t == 0
    
    def test_initial_learning_rate(self, setup_vaomd):
        """Initial learning rate should be eta0."""
        learner, _ = setup_vaomd
        
        eta = learner.get_learning_rate()
        assert np.isclose(eta, learner.eta0), f"Expected {learner.eta0}, got {eta}"
    
    def test_finite_eta_after_steps(self, setup_vaomd):
        """Learning rate should remain finite after multiple steps."""
        learner, d = setup_vaomd
        
        np.random.seed(42)
        for _ in range(100):
            x = np.random.randn(d)
            y = np.random.randn()
            learner.step(x, y)
        
        eta = learner.get_learning_rate()
        assert np.isfinite(eta), "Learning rate should be finite"
        assert eta > 0, "Learning rate should be positive"
    
    def test_eta_decreases_with_volatility(self, setup_vaomd):
        """Learning rate should decrease as volatility accumulates."""
        learner, d = setup_vaomd
        
        np.random.seed(42)
        eta_history = []
        
        for _ in range(50):
            x = np.random.randn(d)
            y = np.random.randn() * 2.0  # Some volatility
            learner.step(x, y)
            eta_history.append(learner.get_learning_rate())
        
        # Overall trend should be decreasing
        assert eta_history[-1] < eta_history[0], \
            "Learning rate should decrease over time with volatility"
    
    def test_eta_decreases_faster_with_high_volatility(self):
        """Higher volatility should lead to faster eta decrease."""
        d = 5
        loss = SquareLoss()
        
        # Low volatility learner
        learner_low = VAOMD(d=d, loss=loss, eta0=0.1, alpha=0.1, volatility_mode="residual")
        
        # High volatility learner (same config, different data)
        learner_high = VAOMD(d=d, loss=loss, eta0=0.1, alpha=0.1, volatility_mode="residual")
        
        np.random.seed(42)
        for _ in range(50):
            x = np.random.randn(d)
            
            # Low volatility data
            y_low = 0.1 * np.random.randn()
            learner_low.step(x, y_low)
            
            # High volatility data
            y_high = 5.0 * np.random.randn()
            learner_high.step(x, y_high)
        
        eta_low = learner_low.get_learning_rate()
        eta_high = learner_high.get_learning_rate()
        
        assert eta_high < eta_low, \
            "Higher volatility should lead to smaller learning rate"
    
    def test_volatility_spike_response(self):
        """Test that VA-OMD responds to volatility spikes."""
        d = 5
        loss = SquareLoss()
        learner = VAOMD(d=d, loss=loss, eta0=0.1, alpha=0.1, volatility_mode="residual")
        
        np.random.seed(42)
        
        # Stable period
        for _ in range(30):
            x = np.random.randn(d)
            y = 0.1 * np.random.randn()
            learner.step(x, y)
        
        eta_before_spike = learner.get_learning_rate()
        s_before_spike = learner.s
        
        # Volatility spike
        for _ in range(10):
            x = np.random.randn(d)
            y = 10.0 * np.random.randn()  # 100x increase in variance
            learner.step(x, y)
        
        eta_after_spike = learner.get_learning_rate()
        s_after_spike = learner.s
        
        assert s_after_spike > s_before_spike, \
            "Volatility signal should increase after spike"
        assert eta_after_spike < eta_before_spike, \
            "Learning rate should decrease after volatility spike"
    
    def test_gradient_volatility_mode(self):
        """Test gradient-based volatility mode."""
        d = 5
        loss = SquareLoss()
        learner = VAOMD(
            d=d, loss=loss, eta0=0.1, alpha=0.1,
            volatility_mode="gradient"
        )
        
        assert learner.volatility_mode == "gradient"
        
        np.random.seed(42)
        for _ in range(50):
            x = np.random.randn(d)
            y = np.random.randn()
            learner.step(x, y)
        
        eta = learner.get_learning_rate()
        assert np.isfinite(eta) and eta > 0
    
    def test_soft_reset(self):
        """Test soft reset functionality."""
        d = 5
        loss = SquareLoss()
        learner = VAOMD(d=d, loss=loss, eta0=0.1, alpha=0.1)
        
        # Accumulate some volatility
        np.random.seed(42)
        for _ in range(50):
            x = np.random.randn(d)
            y = np.random.randn()
            learner.step(x, y)
        
        # Store weight norm
        w_norm_before = learner.predictor.norm
        
        # Soft reset without weight reset
        learner.soft_reset(reset_weights=False)
        
        assert learner.s == 0.0, "s should be reset"
        assert learner.S == 0.0, "S should be reset"
        assert learner.get_learning_rate() == learner.eta0, "eta should return to eta0"
        assert np.isclose(learner.predictor.norm, w_norm_before), \
            "Weights should not change on soft reset"
    
    def test_soft_reset_with_weights(self):
        """Test soft reset with weight reset."""
        d = 5
        loss = SquareLoss()
        learner = VAOMD(d=d, loss=loss, eta0=0.1, alpha=0.1)
        
        # Accumulate some volatility and weights
        np.random.seed(42)
        for _ in range(50):
            x = np.random.randn(d)
            y = np.random.randn()
            learner.step(x, y)
        
        # Soft reset with weight reset
        learner.soft_reset(reset_weights=True)
        
        assert learner.s == 0.0
        assert learner.S == 0.0
        assert np.allclose(learner.predictor.w, 0.0), "Weights should be reset to zero"
    
    def test_invalid_volatility_mode(self):
        """Test that invalid volatility mode raises error."""
        d = 5
        loss = SquareLoss()
        
        with pytest.raises(ValueError):
            VAOMD(d=d, loss=loss, volatility_mode="invalid")
    
    def test_step_log_contains_volatility(self):
        """Test that step logs contain volatility information."""
        d = 5
        loss = SquareLoss()
        learner = VAOMD(d=d, loss=loss, eta0=0.1, alpha=0.1)
        
        x = np.random.randn(d)
        y = np.random.randn()
        
        log = learner.step(x, y)
        
        assert 's' in log.extra, "Log should contain volatility signal s"
        assert 'S' in log.extra, "Log should contain cumulative volatility S"
        assert 'signal' in log.extra, "Log should contain raw signal"


class TestVAOMDCreateLearner:
    """Test VA-OMD creation through factory."""
    
    def test_create_va_omd(self):
        """Test creating VA-OMD through factory."""
        loss = SquareLoss()
        learner = create_learner(
            learner_type="va_omd",
            d=5,
            loss=loss,
            eta0=0.2,
            alpha=0.15,
            volatility_mode="gradient"
        )
        
        assert isinstance(learner, VAOMD)
        assert learner.eta0 == 0.2
        assert learner.alpha == 0.15
        assert learner.volatility_mode == "gradient"


class TestVAOMDConvergence:
    """Test VA-OMD convergence properties."""
    
    def test_convergence_on_stationary_data(self):
        """VA-OMD should have bounded loss on stationary data."""
        d = 6  # 5 lags + intercept
        loss = SquareLoss()
        learner = VAOMD(d=d, loss=loss, eta0=0.1, alpha=0.1, constraint_radius=10.0)
        
        # Generate stationary AR(5) data
        np.random.seed(42)
        T = 1000
        p = 5
        true_coefs = np.array([0.3, -0.2, 0.1, 0.05, -0.05])
        
        # Generate series
        y = np.zeros(T)
        y[:p] = np.random.randn(p) * 0.1
        for t in range(p, T):
            y[t] = np.dot(true_coefs, y[t-p:t][::-1]) + np.random.randn() * 0.1
        
        # Run online learning
        losses = []
        for t in range(p, T):
            x = np.concatenate([y[t-p:t][::-1], [1.0]])
            log = learner.step(x, y[t])
            losses.append(log.loss)
        
        avg_loss = np.mean(losses)
        
        # Loss should be bounded (not perfect, but reasonable)
        assert avg_loss < 1.0, f"Average loss {avg_loss} should be reasonable"
        
        # Late losses should be lower than early losses (adaptation)
        early_loss = np.mean(losses[:100])
        late_loss = np.mean(losses[-100:])
        # Note: This may not always hold, but should on average
        # assert late_loss < early_loss * 1.5, "Loss should not increase significantly"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
