"""Multiturn-factor evaluator: MCQ with shortened context for sentence 6.

Uses only S5 + options for sentence 6 (no multi-turn history from S4).
"""

from src.evaluation.mcq_evaluator import MCQEvaluator


class MultiturnFactorEvaluator(MCQEvaluator):
    """MCQ evaluator with shortened context for sentence 6.

    Sentence 6 is evaluated in isolation (S5 + options only), not as a
    continuation of the sentence 4 conversation. Tests whether the model
    benefits from or is overwhelmed by full audio context.
    """

    pass  # evaluator_config["s6_context_mode"] = "shortened" set at creation
