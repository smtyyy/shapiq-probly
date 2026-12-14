"""Adapt probly representations to scalar predictions for cooperative games."""

from ._context import torch_cpu_context
from ._predictor import ProblyPredictor

__all__ = ["ProblyPredictor", "torch_cpu_context"]
