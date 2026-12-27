"""Scalar cooperative games built from probly prediction representations."""

from ._games import ImageProblyGame, ProblyGame
from ._predictor import ProblyPredictor

__all__ = ["ImageProblyGame", "ProblyGame", "ProblyPredictor"]
