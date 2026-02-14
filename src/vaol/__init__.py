"""
VAOL: Volatility-Adaptive Online Learning for Non-Stationary Time Series

A research implementation of online convex forecasting algorithms that adapt 
learning rates using detected volatility.
"""

__version__ = "0.1.0"
__author__ = "Research Team"

from vaol.config import ExperimentConfig, load_config

__all__ = ["ExperimentConfig", "load_config"]
