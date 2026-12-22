"""Scalar cooperative games built from probly prediction representations.

Each view explains either an aggregate measure or one identified member of a sample.
"""

from ._context import torch_cpu_context
from ._games import ImageProblyGame, ProblyGame
from ._predictor import ProblyPredictor

__all__ = ["ImageProblyGame", "ProblyGame", "ProblyPredictor", "torch_cpu_context"]
