"""
Tests for synthetic data generators.
"""

import numpy as np
import pytest

from vaol.data.synthetic import (
    generate_piecewise_ar,
    generate_smooth_drift_ar,
    generate_volatility_shock,
    generate_ar_coefficients,
)
from vaol.utils.seed import get_rng


class TestDeterminism:
    """Test that generators are deterministic given seed."""
    
    def test_piecewise_ar_deterministic(self):
        """Piecewise AR should be deterministic with same seed."""
        config = {
            "T": 500,
            "n_regimes": 3,
            "p": 3,
            "noise_std": 0.5,
        }
        
        result1 = generate_piecewise_ar(seed=123, **config)
        result2 = generate_piecewise_ar(seed=123, **config)
        
        np.testing.assert_array_equal(result1.y, result2.y, 
            "Same seed should produce identical series")
        np.testing.assert_array_equal(result1.meta["changepoints"], result2.meta["changepoints"])
    
    def test_piecewise_ar_different_seeds(self):
        """Different seeds should produce different series."""
        config = {
            "T": 500,
            "n_regimes": 3,
            "p": 3,
            "noise_std": 0.5,
        }
        
        result1 = generate_piecewise_ar(seed=123, **config)
        result2 = generate_piecewise_ar(seed=456, **config)
        
        assert not np.allclose(result1.y, result2.y), \
            "Different seeds should produce different series"
    
    def test_smooth_drift_deterministic(self):
        """Smooth drift should be deterministic with same seed."""
        config = {
            "T": 500,
            "p": 3,
            "coef_drift_std": 0.01,
            "noise_std": 0.5,
        }
        
        result1 = generate_smooth_drift_ar(seed=789, **config)
        result2 = generate_smooth_drift_ar(seed=789, **config)
        
        np.testing.assert_array_equal(result1.y, result2.y)
        np.testing.assert_array_equal(result1.meta["coef_trajectory"], result2.meta["coef_trajectory"])
    
    def test_volatility_shock_deterministic(self):
        """Volatility shock should be deterministic with same seed."""
        config = {
            "T": 500,
            "p": 3,
            "shock_times": [200, 350],
            "shock_multipliers": [3.0, 0.3],
            "base_noise_std": 1.0,
        }
        
        result1 = generate_volatility_shock(seed=101, **config)
        result2 = generate_volatility_shock(seed=101, **config)
        
        np.testing.assert_array_equal(result1.y, result2.y)


class TestOutputShapes:
    """Test that generators produce correct output shapes."""
    
    @pytest.mark.parametrize("T", [100, 500, 1000])
    def test_piecewise_ar_shape(self, T):
        """Piecewise AR should have correct length."""
        result = generate_piecewise_ar(T=T, n_regimes=3, p=5, noise_std=0.5, seed=42)
        
        assert result.y.shape == (T,), f"Expected shape ({T},), got {result.y.shape}"
        assert result.y.dtype == np.float64
    
    @pytest.mark.parametrize("p", [1, 3, 5, 10])
    def test_piecewise_ar_order(self, p):
        """Coefficient matrices should have correct AR order."""
        T = 500
        n_regimes = 2
        result = generate_piecewise_ar(T=T, n_regimes=n_regimes, p=p, noise_std=0.5, seed=42)
        
        # Each regime should have p coefficients
        for coefs in result.meta["regime_coefs"]:
            assert len(coefs) == p, f"Expected {p} coefficients, got {len(coefs)}"
    
    @pytest.mark.parametrize("T", [100, 500, 1000])
    def test_smooth_drift_shape(self, T):
        """Smooth drift should have correct length."""
        result = generate_smooth_drift_ar(T=T, p=3, coef_drift_std=0.01, noise_std=0.5, seed=42)
        
        assert result.y.shape == (T,)
        assert result.meta["coef_trajectory"].shape[0] == T
    
    @pytest.mark.parametrize("T", [100, 500, 1000])
    def test_volatility_shock_shape(self, T):
        """Volatility shock should have correct length."""
        result = generate_volatility_shock(
            T=T, p=3, shock_times=[T//3], shock_multipliers=[2.0], base_noise_std=1.0, seed=42
        )
        
        assert result.y.shape == (T,)


class TestPiecewiseARProperties:
    """Test properties of piecewise AR generator."""
    
    def test_changepoint_count(self):
        """Should have correct number of changepoints."""
        n_regimes = 4
        result = generate_piecewise_ar(T=1000, n_regimes=n_regimes, p=3, noise_std=0.5, seed=42)
        
        # Changepoints are regime boundaries (excluding start)
        assert len(result.meta["changepoints"]) == n_regimes - 1
    
    def test_changepoints_ordered(self):
        """Changepoints should be in increasing order."""
        result = generate_piecewise_ar(T=1000, n_regimes=5, p=3, noise_std=0.5, seed=42)
        
        cps = result.meta["changepoints"]
        assert all(cps[i] < cps[i+1] for i in range(len(cps)-1)), \
            "Changepoints should be strictly increasing"
    
    def test_changepoints_within_bounds(self):
        """Changepoints should be within series bounds."""
        T = 1000
        result = generate_piecewise_ar(T=T, n_regimes=4, p=3, noise_std=0.5, seed=42)
        
        for cp in result.meta["changepoints"]:
            assert 0 < cp < T, f"Changepoint {cp} should be in (0, {T})"
    
    def test_regime_coefficients_vary(self):
        """Different regimes should have different coefficients."""
        result = generate_piecewise_ar(T=1000, n_regimes=3, p=3, noise_std=0.5, seed=42)
        
        coefs = result.meta["regime_coefs"]
        # At least some regimes should have different coefficients
        assert not np.allclose(coefs[0], coefs[1]) or not np.allclose(coefs[1], coefs[2]), \
            "Regimes should have different coefficients"


class TestSmoothDriftProperties:
    """Test properties of smooth drift generator."""
    
    def test_coefficients_drift(self):
        """Coefficients should drift over time."""
        result = generate_smooth_drift_ar(T=500, p=3, coef_drift_std=0.02, noise_std=0.5, seed=42)
        
        coefs = result.meta["coef_trajectory"]
        
        # Early and late coefficients should be different
        early_coefs = coefs[50]
        late_coefs = coefs[-50]
        
        assert not np.allclose(early_coefs, late_coefs, atol=0.01), \
            "Coefficients should drift over time"
    
    def test_drift_speed_effect(self):
        """Faster drift should lead to larger coefficient changes."""
        T = 500
        p = 3
        
        result_slow = generate_smooth_drift_ar(T=T, p=p, coef_drift_std=0.001, noise_std=0.5, seed=42)
        result_fast = generate_smooth_drift_ar(T=T, p=p, coef_drift_std=0.05, noise_std=0.5, seed=42)
        
        # Calculate total coefficient variation
        coefs_slow = result_slow.meta["coef_trajectory"]
        coefs_fast = result_fast.meta["coef_trajectory"]
        
        var_slow = np.sum(np.diff(coefs_slow, axis=0)**2)
        var_fast = np.sum(np.diff(coefs_fast, axis=0)**2)
        
        assert var_fast > var_slow, "Faster drift should have larger coefficient variation"
    
    def test_coefficients_continuous(self):
        """Coefficients should change smoothly (no jumps)."""
        result = generate_smooth_drift_ar(T=500, p=3, coef_drift_std=0.01, noise_std=0.5, seed=42)
        
        coefs = result.meta["coef_trajectory"]
        
        # Maximum step size should be bounded
        max_step = np.max(np.abs(np.diff(coefs, axis=0)))
        assert max_step < 0.2, f"Coefficient changes should be smooth, got max step {max_step}"


class TestVolatilityShockProperties:
    """Test properties of volatility shock generator."""
    
    def test_shock_times_metadata(self):
        """Metadata should contain shock times."""
        shock_times = [100, 300]
        result = generate_volatility_shock(
            T=500, p=3, shock_times=shock_times, shock_multipliers=[2.0, 0.5], 
            base_noise_std=1.0, seed=42
        )
        
        np.testing.assert_array_equal(result.meta["shock_times"], shock_times)
    
    def test_volatility_changes_at_shocks(self):
        """Volatility should change at shock points."""
        T = 600
        shock_time = 300
        multiplier = 3.0
        base_std = 1.0
        
        # Generate multiple samples to estimate variance
        n_samples = 50
        before_samples = []
        after_samples = []
        
        for seed in range(n_samples):
            result = generate_volatility_shock(
                T=T, p=3, shock_times=[shock_time], shock_multipliers=[multiplier],
                shock_durations=[200],  # Long duration to have enough samples
                base_noise_std=base_std, seed=seed
            )
            y = result.y
            # Use differences to remove AR structure effects
            diffs = np.diff(y)
            before_samples.append(np.var(diffs[100:shock_time-10]))
            after_samples.append(np.var(diffs[shock_time+10:shock_time+100]))
        
        mean_var_before = np.mean(before_samples)
        mean_var_after = np.mean(after_samples)
        
        # After shock, variance should be approximately multiplier^2 times higher
        # (with some tolerance for AR effects)
        ratio = mean_var_after / mean_var_before
        expected_ratio = multiplier ** 2
        
        # Allow generous tolerance due to AR dynamics
        assert ratio > expected_ratio * 0.3, \
            f"Variance ratio {ratio} should be closer to {expected_ratio}"


class TestARCoefficients:
    """Test AR coefficient generator."""
    
    @pytest.mark.parametrize("p", [1, 3, 5, 10])
    def test_correct_order(self, p):
        """Should generate correct number of coefficients."""
        rng = get_rng(42)
        coefs = generate_ar_coefficients(p=p, rng=rng)
        assert len(coefs) == p
    
    def test_deterministic(self):
        """Should be deterministic with same rng seed."""
        rng1 = get_rng(123)
        rng2 = get_rng(123)
        coefs1 = generate_ar_coefficients(p=5, rng=rng1)
        coefs2 = generate_ar_coefficients(p=5, rng=rng2)
        np.testing.assert_array_equal(coefs1, coefs2)
    
    def test_stability(self):
        """Generated coefficients should produce stable AR process."""
        # Generate many coefficient sets and check stability
        for seed in range(20):
            rng = get_rng(seed)
            coefs = generate_ar_coefficients(p=5, rng=rng)
            
            # Check stability via companion matrix eigenvalues
            p = len(coefs)
            companion = np.zeros((p, p))
            companion[0, :] = coefs
            companion[1:, :-1] = np.eye(p-1)
            
            eigenvalues = np.linalg.eigvals(companion)
            max_abs_eig = np.max(np.abs(eigenvalues))
            
            assert max_abs_eig < 1.0, \
                f"AR process should be stable (max eigenvalue {max_abs_eig})"


class TestEdgeCases:
    """Test edge cases and boundary conditions."""
    
    def test_single_regime(self):
        """Should work with single regime."""
        result = generate_piecewise_ar(T=500, n_regimes=1, p=3, noise_std=0.5, seed=42)
        
        assert len(result.y) == 500
        assert len(result.meta["changepoints"]) == 0
        assert len(result.meta["regime_coefs"]) == 1
    
    def test_minimum_length(self):
        """Should work with minimum viable length."""
        p = 3
        result = generate_piecewise_ar(T=p+10, n_regimes=1, p=p, noise_std=0.5, seed=42)
        assert len(result.y) == p + 10
    
    def test_zero_noise(self):
        """Should work with zero noise."""
        result = generate_piecewise_ar(T=100, n_regimes=1, p=3, noise_std=0.0, seed=42)
        assert np.all(np.isfinite(result.y))
    
    def test_no_shocks(self):
        """Volatility shock with empty list should work."""
        result = generate_volatility_shock(
            T=500, p=3, shock_times=[], shock_multipliers=[], base_noise_std=1.0, seed=42
        )
        assert len(result.y) == 500


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
