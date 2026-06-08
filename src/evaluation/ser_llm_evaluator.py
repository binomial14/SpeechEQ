"""SER-LLM evaluator: text evaluator with tone from emotion features (V, A, D).

Reads emotion_features.csv and formats tone using VAD percentile-based rules.
Same flow as text evaluator (S4 then S6, 3 runs, majority vote).
"""

import csv
from pathlib import Path
from typing import Dict, List, Any, Optional

import numpy as np

from src.evaluation.process import determine_option_order
from src.evaluation.text_evaluator import TextEvaluator
from src.prompts.text_prompts import (
    _format_line_emotion,
    get_prompt_text_sentence4,
    get_prompt_text_sentence6,
)


class SERLLMEvaluator(TextEvaluator):
    """Text evaluator with tone from emotion features (emotion_features.csv).

    Same structure as TextEvaluator but tone comes from V, A, D using percentile-based
    Valence, Arousal, Dominance descriptions (no cat).
    """

    REQUIRED_KEYS = ["1", "2", "3", "4_high", "4_low", "5", "6_high", "6_low"]

    def __init__(self, audio_model_provider: str, config: Optional[Dict[str, Any]] = None):
        super().__init__(audio_model_provider, config)
        eval_cfg = self.config.get("evaluator_config", {}) or {}
        path = eval_cfg.get("emotion_features_path", "emotion_features.csv")
        self.emotion_lookup = self._load_emotion_features(path)

    def _load_emotion_features(self, path: str) -> Dict[tuple, Dict[str, Any]]:
        """Load emotion_features.csv into {(example_id, sentence): {v, a, d}}.
        Also computes 25th/75th percentiles for V, A, D and sets self.vad_percentiles.
        """
        lookup = {}
        all_v, all_a, all_d = [], [], []
        p = Path(path)
        if not p.exists():
            self.vad_percentiles = {}
            return lookup
        with open(p, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                example_id = row.get("example_id", "").strip()
                sentence = row.get("sentence", "").strip()
                if not example_id or not sentence:
                    continue
                try:
                    vv, aa, dd = float(row.get("v", 0)), float(row.get("a", 0)), float(row.get("d", 0))
                    all_v.append(vv)
                    all_a.append(aa)
                    all_d.append(dd)
                except (ValueError, TypeError):
                    pass
                lookup[(example_id, sentence)] = {
                    "v": row.get("v", ""),
                    "a": row.get("a", ""),
                    "d": row.get("d", ""),
                }
        if all_v and all_a and all_d:
            self.vad_percentiles = {
                "v": (float(np.percentile(all_v, 25)), float(np.percentile(all_v, 75))),
                "a": (float(np.percentile(all_a, 25)), float(np.percentile(all_a, 75))),
                "d": (float(np.percentile(all_d, 25)), float(np.percentile(all_d, 75))),
            }
        else:
            self.vad_percentiles = {}
        return lookup

    def _get_emotion(self, example_id: str, sentence_key: str) -> Optional[Dict[str, Any]]:
        """Get emotion features for (example_id, sentence_key)."""
        return self.emotion_lookup.get((example_id, sentence_key))

    def _build_context_lines(
        self,
        conversation: List[Dict],
        selected_4: Optional[str] = None,
        max_sentence: int = 5,
        example_id: str = "",
    ) -> str:
        """Build conversation context using VAD-derived tone descriptions.

        For S4 context (max_sentence=3): uses keys 1, 2, 3.
        For S6 context use _build_context_lines_for_s6 instead.
        """
        lines = []
        for sent in sorted(conversation, key=lambda x: x["sentence_number"]):
            if sent["sentence_number"] > max_sentence:
                break
            text = sent["text"]
            sn = sent["sentence_number"]
            sentence_key = str(sn) if sn <= 3 else (f"4_{selected_4}" if sn == 4 and selected_4 else str(sn))
            em = self._get_emotion(example_id, sentence_key)
            if em is None:
                lines.append(f"- Sentence {sn} ({sent['speaker']}): \"{text}\"")
                continue
            line = _format_line_emotion(
                text,
                em.get("v", 0),
                em.get("a", 0),
                em.get("d", 0),
                self.vad_percentiles,
            )
            lines.append(f"- Sentence {sn} ({sent['speaker']}): {line}")
        return "\n".join(lines)

    def _build_context_lines_for_s6(
        self, conversation: List[Dict], selected_4: str, example_id: str
    ) -> str:
        """Build full S6 context (S1-S5) with emotion features."""
        lines = []
        for sent in sorted(conversation, key=lambda x: x["sentence_number"]):
            if sent["sentence_number"] > 5:
                break
            text = sent["text"]
            sn = sent["sentence_number"]
            if sn == 4:
                sentence_key = f"4_{selected_4}"
            else:
                sentence_key = str(sn)
            em = self._get_emotion(example_id, sentence_key)
            if em is None:
                lines.append(f"- Sentence {sn} ({sent['speaker']}): \"{text}\"")
                continue
            line = _format_line_emotion(
                text,
                em.get("v", 0),
                em.get("a", 0),
                em.get("d", 0),
                self.vad_percentiles,
            )
            lines.append(f"- Sentence {sn} ({sent['speaker']}): {line}")
        return "\n".join(lines)

    def _create_text_prompt_sentence4(
        self,
        dataset: Dict[str, Any],
        example_id: str = "",
        run_idx: int = 0,
        num_runs: int = 3,
    ) -> Optional[tuple]:
        """Build S4 text prompt using emotion features. Returns (prompt, high_eq_option) or None."""
        scenario = dataset["scenario"]
        conversation = dataset["conversation"]
        example_id = example_id or dataset.get("dataset_id", "")
        s4 = next((s for s in conversation if s["sentence_number"] == 4), None)
        if not s4:
            return None
        text = s4["text"]
        em_high = self._get_emotion(example_id, "4_high")
        em_low = self._get_emotion(example_id, "4_low")
        if em_high is None or em_low is None:
            return None
        use_option1 = determine_option_order(example_id, 4, run_idx, num_runs)
        if use_option1:
            option1_line = _format_line_emotion(
                text, em_high["v"], em_high["a"], em_high["d"], self.vad_percentiles
            )
            option2_line = _format_line_emotion(
                text, em_low["v"], em_low["a"], em_low["d"], self.vad_percentiles
            )
            high_eq_option = "option1"
        else:
            option1_line = _format_line_emotion(
                text, em_low["v"], em_low["a"], em_low["d"], self.vad_percentiles
            )
            option2_line = _format_line_emotion(
                text, em_high["v"], em_high["a"], em_high["d"], self.vad_percentiles
            )
            high_eq_option = "option2"
        context_lines = self._build_context_lines(
            [s for s in conversation if s["sentence_number"] <= 3],
            max_sentence=3,
            example_id=example_id,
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
        """Build S6 text prompt using emotion features. Returns (prompt, high_eq_option) or None."""
        scenario = dataset["scenario"]
        conversation = dataset["conversation"]
        example_id = example_id or dataset.get("dataset_id", "")
        s6 = next((s for s in conversation if s["sentence_number"] == 6), None)
        if not s6:
            return None
        selected_4 = selected_sentence_4 or "high"
        text = s6["text"]
        em_high = self._get_emotion(example_id, "6_high")
        em_low = self._get_emotion(example_id, "6_low")
        if em_high is None or em_low is None:
            return None
        use_option1 = determine_option_order(example_id, 6, run_idx, num_runs)
        if use_option1:
            option1_line = _format_line_emotion(
                text, em_high["v"], em_high["a"], em_high["d"], self.vad_percentiles
            )
            option2_line = _format_line_emotion(
                text, em_low["v"], em_low["a"], em_low["d"], self.vad_percentiles
            )
            high_eq_option = "option1"
        else:
            option1_line = _format_line_emotion(
                text, em_low["v"], em_low["a"], em_low["d"], self.vad_percentiles
            )
            option2_line = _format_line_emotion(
                text, em_high["v"], em_high["a"], em_high["d"], self.vad_percentiles
            )
            high_eq_option = "option2"
        context_lines = self._build_context_lines_for_s6(
            conversation, selected_4, example_id
        )
        prompt = get_prompt_text_sentence6(
            context_lines=context_lines,
            option1_line=option1_line,
            option2_line=option2_line,
            context=scenario.get("context", ""),
            situation=scenario.get("description", ""),
        )
        return (prompt, high_eq_option)

    def evaluate_sentence_4(
        self,
        dataset: Dict[str, Any],
        example_id: str = "",
        run_idx: int = 0,
        num_runs: int = 3,
    ) -> Dict[str, Any]:
        """Evaluate sentence 4 using emotion features."""
        out = self._create_text_prompt_sentence4(dataset, example_id, run_idx, num_runs)
        if out is None:
            return {"error": "Missing sentence 4 or emotion features", "correct": None}
        prompt, high_eq_option = out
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
        """Evaluate sentence 6 using emotion features."""
        out = self._create_text_prompt_sentence6(
            dataset, selected_sentence_4, example_id, run_idx, num_runs
        )
        if out is None:
            return {"error": "Missing sentence 6 or emotion features", "correct": None}
        prompt, high_eq_option = out
        response = self._generate(prompt)
        return self._parse_decision(response, high_eq_option)
