"""
Seed management for reproducibility.
"""

import random
from typing import Optional

import numpy as np


_GLOBAL_RNG: Optional[np.random.Generator] = None


def set_seed(seed: int) -> np.random.Generator:
    """
    Set global random seed for reproducibility.
    
    Seeds Python's random module, NumPy's legacy random state,
    and creates a new NumPy Generator.
    
    Args:
        seed: Integer seed value
        
    Returns:
        NumPy Generator instance
    """
    global _GLOBAL_RNG
    
    # Python random
    random.seed(seed)
    
    # NumPy legacy (for compatibility)
    np.random.seed(seed)
    
    # NumPy Generator (preferred)
    _GLOBAL_RNG = np.random.default_rng(seed)
    
    return _GLOBAL_RNG


def get_rng(seed: Optional[int] = None) -> np.random.Generator:
    """
    Get a NumPy random generator.
    
    If seed is provided, creates a new generator with that seed.
    Otherwise, returns the global generator (or creates one with default seed).
    
    Args:
        seed: Optional seed for new generator
        
    Returns:
        NumPy Generator instance
    """
    global _GLOBAL_RNG
    
    if seed is not None:
        return np.random.default_rng(seed)
    
    if _GLOBAL_RNG is None:
        _GLOBAL_RNG = np.random.default_rng(42)
    
    return _GLOBAL_RNG
