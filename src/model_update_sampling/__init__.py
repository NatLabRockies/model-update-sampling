"""Plan and evaluate a probability-sample comparison of two model versions."""

from .workflow import design_pilot, evaluate_equivalence, plan_study

__all__ = ["design_pilot", "plan_study", "evaluate_equivalence"]
