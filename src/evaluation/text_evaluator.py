"""Text evaluator: MCQ-style evaluation using text and tone descriptions only (no audio).

Format: "<transcript>" (<tone description>)
Uses the same model initialization as MCQ/multiturn-factor; only data processing differs.
For Qwen: uses QwenAudioProvider.generate_text() (same model, text-only path).
For OpenAI: uses OpenAIProvider for API-based evaluation.
"""

from typing import Dict, List, Any, Optional

from src.evaluation.process import determine_option_order
from src.prompts.text_prompts import (
    _format_line,
    get_prompt_text_sentence4,
    get_prompt_text_sentence6,
)
from src.utils.helpers import extract_json_from_response


class TextEvaluator:
    """Text-only evaluator: uses transcripts + tone descriptions, no audio.

    Same structure as MCQ (S4 then S6, 3 runs, majority vote) but inputs are text.
    Uses the same model init as MCQ: QwenAudioProvider for qwen, OpenAIProvider for openai.
    """

    def __init__(self, audio_model_provider: str, config: Optional[Dict[str, Any]] = None):
        """Initialize with same model provider as MCQ (qwen, openai, etc.)."""
        self.config = config or {}
        self.audio_model = None
        self.llm = None
        self._init_model(audio_model_provider)

    def _init_model(self, provider: str):
        """Use same initialization as MCQEvaluator: AudioModelFactory for qwen, LLM for openai/gemini."""
        if provider == "openai":
            from src.models.llm_providers import OpenAIProvider
            llm_config = self.config.get("models", {}).get("llm", {}).get("providers", {}).get("openai", {})
            self.llm = OpenAIProvider(
                model=llm_config.get("model", "gpt-4o-mini"),
                temperature=llm_config.get("temperature", 0.2),
                max_tokens=llm_config.get("max_tokens", 1024),
            )
        elif provider == "gemini":
            from src.models.llm_providers import GeminiPortkeyProvider
            llm_config = self.config.get("models", {}).get("llm", {}).get("providers", {}).get("gemini", {})
            self.llm = GeminiPortkeyProvider(
                model=llm_config.get("model", "@YOUR_PORTKEY_VIRTUAL_KEY/gemini-2.5-pro"),
                temperature=llm_config.get("temperature", 0.2),
                max_tokens=llm_config.get("max_tokens", 1024),
            )
        else:
            from src.models.audio_models import AudioModelFactory
            from src.utils.helpers import get_audio_provider_config

            audio_config = get_audio_provider_config(self.config, provider)
            self.audio_model = AudioModelFactory.create(provider, audio_config)

    def _generate(self, prompt: str) -> str:
        """Generate response - uses audio_model (Qwen) or llm (OpenAI)."""
        if self.audio_model is not None:
            return self.audio_model.generate_text(prompt)
        return self.llm.generate(prompt)

    def _build_context_lines(
        self,
        conversation: List[Dict],
        selected_4: Optional[str] = None,
        max_sentence: int = 5,
    ) -> str:
        """Build conversation context as 'transcript' (tone) lines."""
        lines = []
        for sent in sorted(conversation, key=lambda x: x["sentence_number"]):
            if sent["sentence_number"] > max_sentence:
                break
            text = sent["text"]
            sn = sent["sentence_number"]
            if sn in (4, 6):
                tone_high = sent.get("tone_high", "")
                tone_low = sent.get("tone_low", "")
                if sn == 4 and selected_4:
                    tone = tone_high if selected_4 == "high" else tone_low
                else:
                    tone = tone_high or tone_low or ""
            else:
                tone = sent.get("tone_high", "") or sent.get("tone_low", "") or ""
            lines.append(f"- Sentence {sn} ({sent['speaker']}): {_format_line(text, tone)}")
        return "\n".join(lines)

    def _create_text_prompt_sentence4(
        self,
        dataset: Dict[str, Any],
        example_id: str = "",
        run_idx: int = 0,
        num_runs: int = 3,
    ) -> Optional[tuple]:
        """Build S4 text prompt. Returns (prompt, high_eq_option) or None if missing data."""
        scenario = dataset["scenario"]
        conversation = dataset["conversation"]
        s4 = next((s for s in conversation if s["sentence_number"] == 4), None)
        if not s4:
            return None
        text = s4["text"]
        tone_high = s4.get("tone_high", "")
        tone_low = s4.get("tone_low", "")
        use_option1 = determine_option_order(example_id, 4, run_idx, num_runs)
        if use_option1:
            option1_line = _format_line(text, tone_high)
            option2_line = _format_line(text, tone_low)
            high_eq_option = "option1"
        else:
            option1_line = _format_line(text, tone_low)
            option2_line = _format_line(text, tone_high)
            high_eq_option = "option2"
        context_lines = self._build_context_lines(
            [s for s in conversation if s["sentence_number"] <= 3],
            max_sentence=3,
        )
        prompt = get_prompt_text_sentence4(
            context_lines=context_lines,
            option1_line=option1_line,
            option2_line=option2_line,
            context=scenario.get("context", ""),
            situation=scenario.get("description", ""),
        )
        return (prompt, high_eq_option)

    def _create_text_prompt_sentence6(
        self,
        dataset: Dict[str, Any],
        selected_sentence_4: str,
        example_id: str = "",
        run_idx: int = 0,
        num_runs: int = 3,
    ) -> Optional[tuple]:
        """Build S6 text prompt. Returns (prompt, high_eq_option) or None if missing data."""
        scenario = dataset["scenario"]
        conversation = dataset["conversation"]
        s6 = next((s for s in conversation if s["sentence_number"] == 6), None)
        if not s6:
            return None
        selected_4 = selected_sentence_4 or "high"
        text = s6["text"]
        tone_high = s6.get("tone_high", "")
        tone_low = s6.get("tone_low", "")
        use_option1 = determine_option_order(example_id, 6, run_idx, num_runs)
        if use_option1:
            option1_line = _format_line(text, tone_high)
            option2_line = _format_line(text, tone_low)
            high_eq_option = "option1"
        else:
            option1_line = _format_line(text, tone_low)
            option2_line = _format_line(text, tone_high)
            high_eq_option = "option2"
        context_lines = self._build_context_lines(conversation, selected_4=selected_4, max_sentence=5)
        prompt = get_prompt_text_sentence6(
            context_lines=context_lines,
            option1_line=option1_line,
            option2_line=option2_line,
            context=scenario.get("context", ""),
            situation=scenario.get("description", ""),
        )
        return (prompt, high_eq_option)

    def _parse_decision_from_dict(
        self,
        decision: Dict[str, Any],
        sentence_num: int,
        method: str,
        high_eq_option: str = "option1",
    ) -> Dict[str, Any]:
        """Parse decision from dict (raw_response from batch). Compatible with process_example_results."""
        raw = decision.get("raw_response", decision.get("response", ""))
        if isinstance(decision.get("selected"), str):
            selected = decision["selected"].lower().replace(" ", "")
            if "option1" in selected or selected in ("option1", "1"):
                selected = "option1"
            elif "option2" in selected or selected in ("option2", "2"):
                selected = "option2"
            else:
                return {"error": "Could not parse selected", "correct": None}
            return {
                "correct": selected == high_eq_option,
                "selected_option": selected,
                "high_eq_option": high_eq_option,
                "reasoning": decision.get("reasoning", ""),
            }
        return self._parse_decision(raw, high_eq_option)

    def _parse_decision(self, response: str, high_eq_option: str) -> Dict[str, Any]:
        """Parse LLM response and determine correctness."""
        decision = extract_json_from_response(response)
        if decision is None:
            response_lower = (response or "").lower()
            if "option1" in response_lower or "option 1" in response_lower or "first" in response_lower:
                decision = {"selected": "option1", "reasoning": response}
            elif "option2" in response_lower or "option 2" in response_lower or "second" in response_lower:
                decision = {"selected": "option2", "reasoning": response}
            else:
                return {"error": "Could not parse decision", "correct": None}
        selected = decision.get("selected", "").lower().replace(" ", "")
        if "option1" in selected or selected in ("option1", "1"):
            selected = "option1"
        elif "option2" in selected or selected in ("option2", "2"):
            selected = "option2"
        else:
            return {"error": "Could not parse selected option", "correct": None}
        is_correct = selected == high_eq_option
        return {
            "correct": is_correct,
            "selected_option": selected,
            "high_eq_option": high_eq_option,
            "reasoning": decision.get("reasoning", ""),
        }

    def evaluate_sentence_4(
        self,
        dataset: Dict[str, Any],
        example_id: str = "",
        run_idx: int = 0,
        num_runs: int = 3,
    ) -> Dict[str, Any]:
        """Evaluate sentence 4: text + tone only."""
        scenario = dataset["scenario"]
        conversation = dataset["conversation"]
        s4 = next((s for s in conversation if s["sentence_number"] == 4), None)
        if not s4:
            return {"error": "Missing sentence 4", "correct": None}
        text = s4["text"]
        tone_high = s4.get("tone_high", "")
        tone_low = s4.get("tone_low", "")
        use_option1 = determine_option_order(example_id, 4, run_idx, num_runs)
        if use_option1:
            option1_line = _format_line(text, tone_high)
            option2_line = _format_line(text, tone_low)
            high_eq_option = "option1"
        else:
            option1_line = _format_line(text, tone_low)
            option2_line = _format_line(text, tone_high)
            high_eq_option = "option2"
        context_lines = self._build_context_lines(
            [s for s in conversation if s["sentence_number"] <= 3],
            max_sentence=3,
        )
        prompt = get_prompt_text_sentence4(
            context_lines=context_lines,
            option1_line=option1_line,
            option2_line=option2_line,
            context=scenario.get("context", ""),
            situation=scenario.get("description", ""),
        )
        response = self._generate(prompt)
        return self._parse_decision(response, high_eq_option)

    def evaluate_sentence_6(
        self,
        dataset: Dict[str, Any],
        selected_sentence_4: Optional[str] = None,
        example_id: str = "",
        run_idx: int = 0,
        num_runs: int = 3,
    ) -> Dict[str, Any]:
        """Evaluate sentence 6: text + tone only."""
        scenario = dataset["scenario"]
        conversation = dataset["conversation"]
        s6 = next((s for s in conversation if s["sentence_number"] == 6), None)
        if not s6:
            return {"error": "Missing sentence 6", "correct": None}
        selected_4 = selected_sentence_4 or "high"
        text = s6["text"]
        tone_high = s6.get("tone_high", "")
        tone_low = s6.get("tone_low", "")
        use_option1 = determine_option_order(example_id, 6, run_idx, num_runs)
        if use_option1:
            option1_line = _format_line(text, tone_high)
            option2_line = _format_line(text, tone_low)
            high_eq_option = "option1"
        else:
            option1_line = _format_line(text, tone_low)
            option2_line = _format_line(text, tone_high)
            high_eq_option = "option2"
        context_lines = self._build_context_lines(conversation, selected_4=selected_4, max_sentence=5)
        prompt = get_prompt_text_sentence6(
            context_lines=context_lines,
            option1_line=option1_line,
            option2_line=option2_line,
            context=scenario.get("context", ""),
            situation=scenario.get("description", ""),
        )
        response = self._generate(prompt)
        return self._parse_decision(response, high_eq_option)

    def run_single_evaluation(
        self,
        dataset: Dict[str, Any],
        run_idx: int,
        num_runs: int,
        example_id: str = "",
    ) -> tuple:
        """Run one full evaluation (S4 + S6). Returns (run_idx, result_4, result_6)."""
        result_4 = self.evaluate_sentence_4(dataset, example_id, run_idx, num_runs)
        if "error" in result_4:
            return (run_idx, result_4, {"error": "S4 failed", "correct": None})
        selected_4 = "high" if result_4.get("correct") else "low"
        result_6 = self.evaluate_sentence_6(
            dataset, selected_sentence_4=selected_4,
            example_id=example_id, run_idx=run_idx, num_runs=num_runs,
        )
        return (run_idx, result_4, result_6)
