"""On-device SER evaluators: VAD (+ optional cat) from data_processing models, no CSV."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

import data_processing
from src.evaluation.process import determine_option_order
from src.evaluation.text_evaluator import TextEvaluator
from src.prompts import text_prompts
from src.prompts.text_prompts import (
    _format_line_emotion,
    get_prompt_text_sentence4,
    get_prompt_text_sentence6,
)


REQUIRED_KEYS = ["1", "2", "3", "4_high", "4_low", "5", "6_high", "6_low"]


class SEROnDeviceBase(TextEvaluator):
    """Text MCQ with SER features computed by data_processing models."""

    def __init__(self, audio_model_provider: str, config: Optional[Dict[str, Any]] = None):
        super().__init__(audio_model_provider, config)
        eval_cfg = self.config.get("evaluator_config", {}) or {}
        self.prompt_name = eval_cfg.get("prompt_name", "001")
        device = eval_cfg.get("device")
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self._device_str = str(device)
        self._vad_processor, self._vad_model, self._vad_device = data_processing.load_vad_model(
            self._device_str
        )
        self._cat_classifier = data_processing.load_categorical_model(self._device_str)
        self.emotion_lookup: Dict[tuple, Dict[str, Any]] = {}
        self.vad_percentiles: Dict[str, tuple] = {}
        self.use_raw_vad: bool = False

    def _finalize_vad_percentiles(self, all_v: List[float], all_a: List[float], all_d: List[float]) -> None:
        if all_v and all_a and all_d:
            self.vad_percentiles = {
                "v": (float(np.percentile(all_v, 25)), float(np.percentile(all_v, 75))),
                "a": (float(np.percentile(all_a, 25)), float(np.percentile(all_a, 75))),
                "d": (float(np.percentile(all_d, 25)), float(np.percentile(all_d, 75))),
            }
        else:
            self.vad_percentiles = {}

    def _try_merge_complete_hf_example(
        self,
        hf: dict,
        all_v: List[float],
        all_a_list: List[float],
        all_d_list: List[float],
    ) -> bool:
        """Run SER on one HF row; merge into lookup only if all REQUIRED_KEYS have valid VAD."""
        example_id = hf.get("dataset_id", "")
        audios = data_processing.collect_audios_from_example(hf)
        label_to_row: Dict[str, Dict[str, Any]] = {}
        for label, arr, sr in audios:
            vad = data_processing.predict_vad(
                self._vad_processor, self._vad_model, self._vad_device, arr, sr
            )
            if vad is None:
                return False
            v, a, d = vad
            row: Dict[str, Any] = {"v": v, "a": a, "d": d}
            if self.use_raw_vad and self._cat_classifier:
                cat = data_processing.predict_categorical(self._cat_classifier, arr, sr)
                if cat:
                    row["cat"] = cat
            label_to_row[label] = row
        for key in REQUIRED_KEYS:
            if key not in label_to_row:
                return False
        for label, row in label_to_row.items():
            self.emotion_lookup[(example_id, label)] = row
            all_v.append(float(row["v"]))
            all_a_list.append(float(row["a"]))
            all_d_list.append(float(row["d"]))
        return True

    def prebuild_first_n_complete_from_dataset(self, ds: Any, n: int) -> List[dict]:
        """SER on the **first ``n`` rows only** (indices ``0 .. n-1``).

        Rows that are not fully complete are skipped (no merge). Does not scan past
        row ``n-1``. Percentiles use VAD from successfully merged rows only.
        """
        self.emotion_lookup.clear()
        all_v: List[float] = []
        all_a_list: List[float] = []
        all_d_list: List[float] = []
        out: List[dict] = []
        row_limit = min(int(n), len(ds))
        for i in range(row_limit):
            hf = ds[i]
            if self._try_merge_complete_hf_example(hf, all_v, all_a_list, all_d_list):
                out.append(hf)
        self._finalize_vad_percentiles(all_v, all_a_list, all_d_list)
        return out

    def prebuild_from_hf_examples(self, hf_examples: List[dict]) -> None:
        """Fill emotion_lookup and vad_percentiles from a list of HF examples (untimed)."""
        self.emotion_lookup.clear()
        all_v: List[float] = []
        all_a_list: List[float] = []
        all_d_list: List[float] = []

        for hf in hf_examples:
            example_id = hf.get("dataset_id", "")
            audios = data_processing.collect_audios_from_example(hf)
            for label, arr, sr in audios:
                vad = data_processing.predict_vad(
                    self._vad_processor, self._vad_model, self._vad_device, arr, sr
                )
                if vad is None:
                    continue
                v, a, d = vad
                all_v.append(v)
                all_a_list.append(a)
                all_d_list.append(d)
                row: Dict[str, Any] = {"v": v, "a": a, "d": d}
                if self.use_raw_vad and self._cat_classifier:
                    cat = data_processing.predict_categorical(
                        self._cat_classifier, arr, sr
                    )
                    if cat:
                        row["cat"] = cat
                self.emotion_lookup[(example_id, label)] = row

        self._finalize_vad_percentiles(all_v, all_a_list, all_d_list)

    def ser_example_complete(self, example_id: str) -> bool:
        for key in REQUIRED_KEYS:
            em = self.emotion_lookup.get((example_id, key))
            if em is None:
                return False
            try:
                float(em["v"])
                float(em["a"])
                float(em["d"])
            except (KeyError, TypeError, ValueError):
                return False
        return True

    def _get_emotion(self, example_id: str, sentence_key: str) -> Optional[Dict[str, Any]]:
        return self.emotion_lookup.get((example_id, sentence_key))

    def _format_option_line(self, text: str, em: Dict[str, Any]) -> str:
        raise NotImplementedError

    def _build_context_lines(
        self,
        conversation: List[Dict],
        selected_4: Optional[str] = None,
        max_sentence: int = 5,
        example_id: str = "",
    ) -> str:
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
            lines.append(f"- Sentence {sn} ({sent['speaker']}): {self._format_option_line(text, em)}")
        return "\n".join(lines)

    def _build_context_lines_for_s6(
        self, conversation: List[Dict], selected_4: str, example_id: str
    ) -> str:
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
            lines.append(f"- Sentence {sn} ({sent['speaker']}): {self._format_option_line(text, em)}")
        return "\n".join(lines)

    def _create_text_prompt_sentence4(
        self,
        dataset: Dict[str, Any],
        example_id: str = "",
        run_idx: int = 0,
        num_runs: int = 3,
    ) -> Optional[tuple]:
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
            option1_line = self._format_option_line(text, em_high)
            option2_line = self._format_option_line(text, em_low)
            high_eq_option = "option1"
        else:
            option1_line = self._format_option_line(text, em_low)
            option2_line = self._format_option_line(text, em_high)
            high_eq_option = "option2"
        context_lines = self._build_context_lines(
            [s for s in conversation if s["sentence_number"] <= 3],
            max_sentence=3,
            example_id=example_id,
        )
        ctx, sit = scenario.get("context", ""), scenario.get("description", "")
        if self.prompt_name == "001":
            prompt = text_prompts.get_prompt_text_sentence4_001(
                context_lines, option1_line, option2_line, ctx, sit
            )
        else:
            prompt = get_prompt_text_sentence4(
                context_lines, option1_line, option2_line, ctx, sit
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
            option1_line = self._format_option_line(text, em_high)
            option2_line = self._format_option_line(text, em_low)
            high_eq_option = "option1"
        else:
            option1_line = self._format_option_line(text, em_low)
            option2_line = self._format_option_line(text, em_high)
            high_eq_option = "option2"
        ctx, sit = scenario.get("context", ""), scenario.get("description", "")

        if self.prompt_name == "001":
            s4 = next((s for s in conversation if s["sentence_number"] == 4), None)
            s5 = next((s for s in conversation if s["sentence_number"] == 5), None)
            if not s4 or not s5:
                return None
            s4_text = s4["text"]
            sentence_key_4 = f"4_{selected_4}"
            em_s4 = self._get_emotion(example_id, sentence_key_4)
            if em_s4 is None:
                return None
            selected_s4_line = self._format_option_line(s4_text, em_s4)
            em5 = self._get_emotion(example_id, "5")
            if em5 is None:
                return None
            s5_line = self._format_option_line(s5["text"], em5)
            prompt = text_prompts.get_prompt_text_sentence6_001(
                selected_s4_line,
                s5_line,
                option1_line,
                option2_line,
                ctx,
                sit,
            )
        else:
            context_lines = self._build_context_lines_for_s6(
                conversation, selected_4, example_id
            )
            prompt = get_prompt_text_sentence6(
                context_lines,
                option1_line,
                option2_line,
                ctx,
                sit,
            )
        return (prompt, high_eq_option)


class SERLLMOnDeviceEvaluator(SEROnDeviceBase):
    """SER with percentile-based tone phrases (same as CSV ser_llm)."""

    use_raw_vad = False

    def _format_option_line(self, text: str, em: Dict[str, Any]) -> str:
        return _format_line_emotion(
            text,
            float(em["v"]),
            float(em["a"]),
            float(em["d"]),
            self.vad_percentiles,
        )


class SERRawLLMEvaluator(SEROnDeviceBase):
    """SER with raw numeric VAD (+ categorical if SpeechBrain loads)."""

    use_raw_vad = True

    def _format_option_line(self, text: str, em: Dict[str, Any]) -> str:
        v, a, d = float(em["v"]), float(em["a"]), float(em["d"])
        cat = em.get("cat")
        if cat:
            return f'"{text}" (v={v:.4f}, a={a:.4f}, d={d:.4f}, cat={cat})'
        return f'"{text}" (v={v:.4f}, a={a:.4f}, d={d:.4f})'
