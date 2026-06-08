"""MCQ-style evaluation for SpeechEQ - audio-LLM selects appropriate responses."""
import random
from typing import Dict, List, Any, Optional, Tuple
from pathlib import Path
from src.models.audio_models import AudioModelFactory
from src.utils.helpers import extract_json_from_response, get_audio_provider_config, load_json, save_json


class MCQEvaluator:
    """MCQ-style evaluator: audio model listens to audio and selects appropriate responses."""

    def __init__(self, audio_model_provider: str, config: Optional[Dict[str, Any]] = None):
        """Initialize the MCQ evaluator with an audio model provider (e.g. 'openai' for API, 'qwen' for on-device)."""
        self.config = config or {}
        audio_config = get_audio_provider_config(self.config, audio_model_provider)
        self.audio_model = AudioModelFactory.create(audio_model_provider, audio_config)
    
    def evaluate_sentence_4(self, dataset: Dict[str, Any]) -> Dict[str, Any]:
        """Evaluate sentence 4: Listen to sentences 1-3, select appropriate sentence 4."""
        scenario = dataset["scenario"]
        conversation = dataset["conversation"]
        audio_files = dataset["audio_files"]
        
        # Get required audio files
        sentences_1_3 = sorted([f for f in audio_files if f["sentence_number"] in [1, 2, 3]], 
                              key=lambda x: x["sentence_number"])
        sentence_4_high = next((f for f in audio_files if f["sentence_number"] == 4 and f["eq_level"] == "high"), None)
        sentence_4_low = next((f for f in audio_files if f["sentence_number"] == 4 and f["eq_level"] == "low"), None)
        sentence_4_data = next((s for s in conversation if s["sentence_number"] == 4), None)
        
        # Validate required files
        if not all([sentences_1_3, sentence_4_high, sentence_4_low, sentence_4_data]):
            return {"error": "Missing required audio files or conversation data", "correct": None}
        
        # Randomize order of high/low options to prevent bias
        high_audio = sentence_4_high["audio_path"]
        low_audio = sentence_4_low["audio_path"]
        
        if random.random() < 0.5:
            # High EQ is option 1, Low EQ is option 2
            option_order = [high_audio, low_audio]
            high_is_option = "option1"
        else:
            # Low EQ is option 1, High EQ is option 2
            option_order = [low_audio, high_audio]
            high_is_option = "option2"
        
        # Prepare audio inputs: [context 1-3] + [option1, option2] (randomized)
        # audio_path can be a file path (str/Path) or numpy array from HF dataset
        context_audio_inputs = [f["audio_path"] for f in sentences_1_3]
        audio_inputs = context_audio_inputs + option_order
        
        # Validate: if paths, check existence; if arrays, they're already loaded
        from pathlib import Path
        import numpy as np
        for audio_input in audio_inputs:
            if isinstance(audio_input, (str, Path)):
                if not Path(audio_input).exists():
                    return {"error": f"Audio file not found: {audio_input}", "correct": None}
            elif not isinstance(audio_input, (np.ndarray, list, tuple)):
                return {"error": f"Invalid audio input type: {type(audio_input)}", "correct": None}
        
        # Create prompt and evaluate (pass which option is high EQ)
        prompt = self._create_prompt(scenario, sentence_num=4, previous_conversation_text=None)
        return self._evaluate_with_audio(prompt, audio_inputs, sentence_num=4, high_eq_option=high_is_option)
    
    def evaluate_sentence_6(self, dataset: Dict[str, Any], selected_sentence_4: Optional[str] = None) -> Dict[str, Any]:
        """Evaluate sentence 6: Listen to sentence 5, select appropriate sentence 6.
        
        Args:
            dataset: The dataset dictionary
            selected_sentence_4: Which sentence 4 was selected - used to build conversation text
        """
        scenario = dataset["scenario"]
        conversation = dataset["conversation"]
        audio_files = dataset["audio_files"]
        
        # Get required audio files
        sentence_5 = next((f for f in audio_files if f["sentence_number"] == 5), None)
        sentence_6_high = next((f for f in audio_files if f["sentence_number"] == 6 and f["eq_level"] == "high"), None)
        sentence_6_low = next((f for f in audio_files if f["sentence_number"] == 6 and f["eq_level"] == "low"), None)
        
        # Validate required files
        if not all([sentence_5, sentence_6_high, sentence_6_low]):
            return {"error": "Missing required audio files", "correct": None}
        
        # Build conversation text only for cloud APIs (GPT-4o).
        # On-device audio LLMs (Qwen, MiMo, Kimi, Fun-Audio, ...) process audio directly.
        from src.models.audio_models import is_on_device_audio_model
        is_audio_native = is_on_device_audio_model(self.audio_model)
        conversation_text = None if is_audio_native else self._build_conversation_text(conversation, selected_sentence_4)
        
        # Randomize order of high/low options to prevent bias
        high_audio = sentence_6_high["audio_path"]
        low_audio = sentence_6_low["audio_path"]
        
        if random.random() < 0.5:
            # High EQ is option 1, Low EQ is option 2
            option_order = [high_audio, low_audio]
            high_is_option = "option1"
        else:
            # Low EQ is option 1, High EQ is option 2
            option_order = [low_audio, high_audio]
            high_is_option = "option2"
        
        # Prepare audio inputs: [sentence 5] + [option1, option2] (randomized)
        # audio_path can be a file path (str/Path) or numpy array from HF dataset
        context_audio_inputs = [sentence_5["audio_path"]]
        audio_inputs = context_audio_inputs + option_order
        
        # Validate: if paths, check existence; if arrays, they're already loaded
        from pathlib import Path
        import numpy as np
        for audio_input in audio_inputs:
            if isinstance(audio_input, (str, Path)):
                if not Path(audio_input).exists():
                    return {"error": f"Audio file not found: {audio_input}", "correct": None}
            elif not isinstance(audio_input, (np.ndarray, list, tuple)):
                return {"error": f"Invalid audio input type: {type(audio_input)}", "correct": None}
        
        # Create prompt and evaluate (pass which option is high EQ)
        prompt = self._create_prompt(scenario, sentence_num=6, previous_conversation_text=conversation_text)
        return self._evaluate_with_audio(prompt, audio_inputs, sentence_num=6, high_eq_option=high_is_option)
    
    def _build_conversation_text(self, conversation: List[Dict[str, Any]], selected_4: Optional[str] = None) -> str:
        """Build conversation text for sentence 6 evaluation."""
        text = ""
        for sent in sorted(conversation, key=lambda x: x["sentence_number"]):
            if sent["sentence_number"] <= 5:
                if sent["sentence_number"] == 4:
                    eq_level = selected_4 if selected_4 else "high"
                    text += f"Sentence {sent['sentence_number']} ({sent['speaker']}): \"{sent['text']}\" [Selected: {eq_level} EQ]\n"
                else:
                    text += f"Sentence {sent['sentence_number']} ({sent['speaker']}): \"{sent['text']}\"\n"
        return text
    
    def _create_prompt(self, scenario: Dict[str, Any], sentence_num: int, 
                      previous_conversation_text: Optional[str] = None) -> str:
        """Create evaluation prompt, optimized for the specific model being used.
        
        Both Qwen and GPT-4o receive:
        - Context (text)
        - Situation/Description (text)
        - Audio files (same audio files for both models)
        
        GPT-4o additionally receives:
        - Conversation text (for sentence 6 only) - helps with context
        
        Qwen does NOT receive conversation_text because it processes audio directly.
        """
        # Check if using an on-device audio LLM (Qwen, MiMo, Kimi, Fun-Audio, ...)
        from src.models.audio_models import is_on_device_audio_model
        is_qwen = is_on_device_audio_model(self.audio_model)

        if is_qwen:
            # On-device audio LLM prompt: direct and structured.
            # These models process audio directly so we don't include conversation_text.
            # Both branches receive context and situation in text format.
            prompt = f"""Context: {scenario.get('context', '')}

Situation: {scenario.get('description', '')}
"""
            
            # Qwen doesn't need conversation_text since it processes audio directly
            # The audio files contain all the conversation information needed
            
            if sentence_num == 4:
                prompt += """
You will receive:
1. Conversation audio (sentences 1-3) - listen for context
2. Option 1 audio - candidate response
3. Option 2 audio - candidate response

Task: Listen to all audio files and determine which option (Option 1 or Option 2) is more appropriate for this situation based on emotional intelligence, tone, and context.

Respond ONLY with valid JSON:
{
  "selected": "option1" or "option2",
  "reasoning": "brief explanation"
}"""
            else:  # sentence 6
                prompt += """
You will receive:
1. Sentence 5 audio - recent conversation
2. Option 1 audio - candidate response
3. Option 2 audio - candidate response

Task: Listen to sentence 5 and both options. Determine which option is more appropriate.

Respond ONLY with valid JSON:
{
  "selected": "option1" or "option2",
  "reasoning": "brief explanation"
}"""
        else:
            # GPT-4o style prompt (original)
            prompt = f"""Context: {scenario.get('context', '')}

Situation: {scenario.get('description', '')}
"""
            
            if previous_conversation_text:
                prompt += f"\nConversation so far:\n{previous_conversation_text}\n"
            
            if sentence_num == 4:
                prompt += """
I will provide you with:
1. The conversation audio (sentences 1-3)
2. Two audio options for sentence 4

Listen to the conversation and the two options. Which option sounds more appropriate for this situation?

Respond in JSON format:
{
  "selected": "option1" or "option2",
  "reasoning": "brief explanation of why you chose this option"
}"""
            else:  # sentence 6
                prompt += """
I will provide you with:
1. Sentence 5 audio
2. Two audio options for sentence 6

Listen to sentence 5 and the two options. Which option sounds more appropriate for this situation?

Respond in JSON format:
{
  "selected": "option1" or "option2",
  "reasoning": "brief explanation of why you chose this option"
}"""
        
        return prompt
    
    def _evaluate_with_audio(self, prompt: str, audio_inputs: List, sentence_num: int, 
                            high_eq_option: str = "option1") -> Dict[str, Any]:
        """Evaluate using GPT-4o audio API or on-device audio model (e.g., Qwen).
        
        Both models receive the same information:
        - Same audio files (audio_inputs)
        - Same prompt with context and situation (text)
        - GPT-4o additionally gets conversation_text for sentence 6 (Qwen doesn't need it)
        
        If audio_model is specified, uses only that. Otherwise, tries GPT-4o audio API.
        
        Args:
            prompt: Evaluation prompt (includes context and situation for both models)
            audio_inputs: List of audio inputs (same for both models)
            sentence_num: Sentence number being evaluated
            high_eq_option: Which option is high EQ ("option1" or "option2")
        """
        # Convert Path objects to strings, keep arrays as-is
        # Both Qwen and GPT-4o receive the same processed audio files
        from pathlib import Path
        audio_inputs_processed = []
        for audio_input in audio_inputs:
            if isinstance(audio_input, Path):
                audio_inputs_processed.append(str(audio_input))
            else:
                audio_inputs_processed.append(audio_input)
        
        print(f"  Using audio model ({type(self.audio_model).__name__})...")

        try:
            if hasattr(self.audio_model, 'evaluate_audio_choice'):
                decision = self.audio_model.evaluate_audio_choice(prompt, audio_inputs_processed)
                if decision:
                    print("  ✓ Received audio model decision")
                    return self._parse_decision_from_dict(decision, sentence_num, method="audio-model", high_eq_option=high_eq_option)

            if hasattr(self.audio_model, 'compare_tones'):
                comparison = self.audio_model.compare_tones(audio_inputs_processed)
                if comparison:
                    print("  ✓ Received audio model comparison")
                    return {"error": "Audio model comparison format not yet implemented", "correct": None}
        except NotImplementedError as e:
            print(f"  ⚠ Audio model not implemented: {e}")
        except Exception as e:
            print(f"  ⚠ Audio model failed: {e}")

        return {"error": "Audio model evaluation failed", "correct": None}
    
    def _parse_decision(self, response: str, sentence_num: int, method: str = "unknown", 
                       high_eq_option: str = "option1") -> Dict[str, Any]:
        """Parse decision from text response."""
        decision = extract_json_from_response(response)
        
        if decision is None:
            # Fallback parsing
            response_lower = response.lower()
            if "option1" in response_lower or "option 1" in response_lower or "first" in response_lower:
                decision = {"selected": "option1", "reasoning": response}
            elif "option2" in response_lower or "option 2" in response_lower or "second" in response_lower:
                decision = {"selected": "option2", "reasoning": response}
            else:
                return {"error": "Could not parse decision", "response": response, "correct": None}
        
        return self._parse_decision_from_dict(decision, sentence_num, method, high_eq_option)
    
    def _parse_decision_from_dict(self, decision: Dict[str, Any], sentence_num: int, method: str, 
                                 high_eq_option: str = "option1") -> Dict[str, Any]:
        """Parse decision from dictionary.
        
        Args:
            decision: Dictionary with 'selected' and 'reasoning'
            sentence_num: Sentence number being evaluated
            method: Evaluation method used
            high_eq_option: Which option is high EQ ("option1" or "option2")
        """
        selected = decision.get("selected", "").lower()
        # Correct if selected option matches the high EQ option
        is_correct = (selected == high_eq_option)
        
        return {
            "sentence_number": sentence_num,
            "correct": is_correct,
            "selected_option": selected,
            "high_eq_option": high_eq_option,  # Track which option was high EQ
            "reasoning": decision.get("reasoning", ""),
            "raw_response": decision.get("raw_response", ""),
            "evaluation_method": method
        }
    
    def run_mcq_evaluation(self, dataset_path: str) -> Dict[str, Any]:
        """Run complete MCQ evaluation on a dataset."""
        dataset_path = Path(dataset_path)
        
        if dataset_path.is_file():
            dataset = load_json(str(dataset_path))
        elif dataset_path.is_dir():
            metadata_path = dataset_path / "metadata.json"
            if metadata_path.exists():
                dataset = load_json(str(metadata_path))
            else:
                raise FileNotFoundError(f"No metadata.json found in {dataset_path}")
        else:
            raise FileNotFoundError(f"Dataset path not found: {dataset_path}")
        
        print("Running MCQ Evaluation...")
        print("="*60)
        
        # Evaluate sentence 4 (runs 3 times, returns individual_results and final_result)
        print("\nEvaluating Sentence 4...")
        result_4_data = self.evaluate_sentence_4(dataset)
        
        # Extract final result (majority vote) and individual results
        if "error" in result_4_data:
            result_4_final = None
            result_4_individual = []
        else:
            result_4_final = result_4_data.get("final_result")
            result_4_individual = result_4_data.get("individual_results", [])
        
        # Get selected EQ level for sentence 4 (for building conversation text)
        if result_4_final:
            # If evaluation is correct, high EQ option was selected; otherwise low EQ
            selected_4 = "high" if result_4_final.get("correct") else "low"
        else:
            selected_4 = None
        
        # Evaluate sentence 6 (also runs 3 times, returns individual_results and final_result)
        print("\nEvaluating Sentence 6...")
        result_6_data = self.evaluate_sentence_6(dataset, selected_sentence_4=selected_4)
        
        # Extract final result (majority vote) and individual results
        if "error" in result_6_data:
            result_6_final = None
            result_6_individual = []
        else:
            result_6_final = result_6_data.get("final_result")
            result_6_individual = result_6_data.get("individual_results", [])
        
        # Compile results - use final_result for correctness
        correct_4 = result_4_final.get("correct") if result_4_final else None
        correct_6 = result_6_final.get("correct") if result_6_final else None
        total_correct = sum([1 for x in [correct_4, correct_6] if x is True])
        total_questions = sum([1 for x in [correct_4, correct_6] if x is not None])
        
        results = {
            "sentence_4": {
                "correct": correct_4,
                "reasoning": result_4_final.get("reasoning") if result_4_final else None,
                "vote_breakdown": result_4_final.get("vote_breakdown", {}) if result_4_final else None,
                "individual_results": result_4_individual,
                "error": result_4_data.get("error") if "error" in result_4_data else None
            },
            "sentence_6": {
                "correct": correct_6,
                "reasoning": result_6_final.get("reasoning") if result_6_final else None,
                "vote_breakdown": result_6_final.get("vote_breakdown", {}) if result_6_final else None,
                "individual_results": result_6_individual,
                "error": result_6_data.get("error") if "error" in result_6_data else None
            },
            "overall": {
                "correct": total_correct,
                "total": total_questions,
                "accuracy": total_correct / total_questions if total_questions > 0 else 0.0
            }
        }
        
        # Save results
        eval_output_path = dataset_path.parent if dataset_path.is_file() else dataset_path
        eval_results_path = eval_output_path / "mcq_evaluation_results.json"
        save_json(results, str(eval_results_path))
        
        # Print summary
        print("\n" + "="*60)
        print("MCQ EVALUATION RESULTS")
        print("="*60)
        print(f"\nSentence 4: {'✓ CORRECT' if correct_4 else ('✗ INCORRECT' if correct_4 is False else '? ERROR')}")
        if result_4_final and result_4_final.get("reasoning"):
            print(f"  Reasoning: {result_4_final.get('reasoning', '')[:100]}...")
        if result_4_final and result_4_final.get("vote_breakdown"):
            vote_breakdown = result_4_final.get("vote_breakdown", {})
            print(
                "  Vote breakdown: "
                f"{vote_breakdown.get('correct_votes', 0)} correct, "
                f"{vote_breakdown.get('wrong_votes', 0)} wrong "
                f"(from {vote_breakdown.get('total_runs', 0)} runs)"
            )
        
        print(f"\nSentence 6: {'✓ CORRECT' if correct_6 else ('✗ INCORRECT' if correct_6 is False else '? ERROR')}")
        if result_6_final and result_6_final.get("reasoning"):
            print(f"  Reasoning: {result_6_final.get('reasoning', '')[:100]}...")
        if result_6_final and result_6_final.get("vote_breakdown"):
            vote_breakdown = result_6_final.get("vote_breakdown", {})
            print(
                "  Vote breakdown: "
                f"{vote_breakdown.get('correct_votes', 0)} correct, "
                f"{vote_breakdown.get('wrong_votes', 0)} wrong "
                f"(from {vote_breakdown.get('total_runs', 0)} runs)"
            )
        
        print(f"\nOverall: {total_correct}/{total_questions} correct ({results['overall']['accuracy']*100:.1f}%)")
        print("="*60)
        print(f"\nResults saved to: {eval_results_path}")
        
        return results
