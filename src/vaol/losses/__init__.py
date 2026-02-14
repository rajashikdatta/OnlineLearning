"""Loss functions for online learning."""

from vaol.losses.base import Loss
from vaol.losses.square import SquareLoss
from vaol.losses.huber import HuberLoss

__all__ = [
    "Loss",
    "SquareLoss",
    "HuberLoss",
]
