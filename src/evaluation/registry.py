"""Evaluator registry for pluggable evaluation methods.

Each evaluator is registered with:
- evaluator_class: The class to instantiate
- uses_audio_pipeline: If True, uses the existing batch audio flow in evaluate.py.
  If False, the evaluator handles evaluation itself (e.g., TextEvaluator).
"""

from typing import Dict, Any, Optional, Tuple, Type

from src.evaluation.mcq_evaluator import MCQEvaluator
from src.evaluation.persona_evaluator import PersonaEvaluator
from src.evaluation.multiturn_factor_evaluator import MultiturnFactorEvaluator
from src.evaluation.text_evaluator import TextEvaluator
from src.evaluation.ser_llm_evaluator import SERLLMEvaluator


# Registry: evaluator_name -> (evaluator_class, uses_audio_pipeline: bool)
EVALUATOR_REGISTRY: Dict[str, Tuple[Type, bool]] = {
    "mcq": (MCQEvaluator, True),
    "persona": (PersonaEvaluator, True),
    "multiturn-factor": (MultiturnFactorEvaluator, True),
    "text": (TextEvaluator, False),
    "ser_llm": (SERLLMEvaluator, False),
}


def register_evaluator(name: str, evaluator_class: Type, uses_audio_pipeline: bool = True) -> None:
    """Register an evaluator by name.

    Args:
        name: Unique evaluator identifier (e.g., "persona", "multiturn-factor", "text")
        evaluator_class: The evaluator class (must have same init signature as MCQEvaluator
            or accept **kwargs for config)
        uses_audio_pipeline: Whether this evaluator uses the batch audio flow
    """
    EVALUATOR_REGISTRY[name] = (evaluator_class, uses_audio_pipeline)


def create_evaluator(
    evaluator_name: str,
    audio_model_provider: str,
    config: Dict[str, Any],
    evaluator_config: Optional[Dict[str, Any]] = None,
) -> Tuple[Any, bool]:
    """Create an evaluator instance by name.

    Args:
        evaluator_name: Name from registry (e.g., "mcq", "persona", "multiturn-factor", "text")
        audio_model_provider: Provider for audio model ("openai", "qwen", etc.)
        config: Full config dict (audio_models, llm, etc.)
        evaluator_config: Optional evaluator-specific config (identity_preset, s6_context_mode, etc.)

    Returns:
        Tuple of (evaluator_instance, uses_audio_pipeline)

    Raises:
        ValueError: If evaluator_name is not registered
    """
    if evaluator_name not in EVALUATOR_REGISTRY:
        available = ", ".join(EVALUATOR_REGISTRY.keys())
        raise ValueError(
            f"Unknown evaluator '{evaluator_name}'. Available: {available}"
        )
    evaluator_class, uses_audio_pipeline = EVALUATOR_REGISTRY[evaluator_name]

    # Merge evaluator_config into config for evaluators that need it
    merged_config = dict(config) if config else {}
    if evaluator_config:
        merged_config["evaluator_config"] = evaluator_config

    # Instantiate - MCQEvaluator and wrappers accept (audio_model_provider, config)
    evaluator = evaluator_class(
        audio_model_provider=audio_model_provider,
        config=merged_config,
    )

    # Store evaluator name and config on instance for results saving
    evaluator.evaluator_name = evaluator_name
    evaluator.evaluator_config = evaluator_config or {}

    # Pass evaluator_config to audio model (e.g., persona identity for S4 and S6)
    if hasattr(evaluator, "audio_model") and evaluator.audio_model is not None:
        evaluator.audio_model.evaluator_config = evaluator.evaluator_config

    return evaluator, uses_audio_pipeline


def list_evaluators() -> list:
    """Return list of registered evaluator names."""
    return list(EVALUATOR_REGISTRY.keys())
