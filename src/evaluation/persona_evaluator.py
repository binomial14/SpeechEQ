"""Persona evaluator: MCQ with identity/roleplay added to system prompt."""

from src.evaluation.mcq_evaluator import MCQEvaluator


class PersonaEvaluator(MCQEvaluator):
    """MCQ evaluator with identity/roleplay injected into the system prompt.

    Same behavior as MCQEvaluator but evaluator_config can include:
    - identity_preset: Name of preset (e.g., "patient_therapist")
    - identity: Dict with demographics, occupation, traits for custom identity
    """

    pass  # Logic handled by get_system_message() with identity params; no overrides needed
