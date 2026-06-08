"""Separated text and audio generation for SpeechEQ.

This module provides:
- TextGenerator: Generates text content (scenarios, conversations, personas, tones) and saves to JSON
- AudioGenerator: Reads JSON text content and generates audio files, creating final datasets

"""
import json
import re
import shutil
import hashlib
import uuid
import threading
from typing import Dict, List, Any, Optional, Set, Tuple
from pathlib import Path
from datetime import datetime
from src.models.llm_providers import LLMFactory
from src.models.tts_providers import TTSFactory
from src.data_generation.filters import PreTTSFilter, PostTTSFilter
from src.utils.helpers import extract_json_from_response, save_json


class TextGenerator:
    """Generates text content (scenarios, conversations, personas, tones) and saves to JSON."""
    
    def __init__(self, llm_provider: str = "openai",
                 config: Optional[Dict[str, Any]] = None,
                 shared_duplicate_hashes: Optional[Set[str]] = None,
                 duplicate_lock: Optional[threading.Lock] = None,
                 id_counter: Optional[Dict[str, Any]] = None):
        """Initialize the text generator.
        
        Args:
            llm_provider: LLM provider name (e.g., "openai", "anthropic", "qwen")
            config: Configuration dictionary
            shared_duplicate_hashes: Shared set of example hashes for duplicate detection
            duplicate_lock: Lock for thread-safe access to shared_duplicate_hashes
            id_counter: Shared dict with 'lock' and 'value' for generating unique dataset IDs
        """
        self.llm = LLMFactory.create(
            llm_provider,
            config.get("llm", {}).get("providers", {}).get(llm_provider, {}) if config else None
        )
        self.config = config or {}
        
        # Initialize pre-TTS filter (for conversation filtering)
        self.pre_tts_filter = PreTTSFilter(llm_provider=llm_provider, config=config)
        
        # Get generation settings
        gen_config = self.config.get("generation", {})
        self.num_sentences = gen_config.get("num_sentences", 6)
        self.num_speakers = gen_config.get("num_speakers", 2)
        self.tone_variation_sentences = gen_config.get("tone_variation_sentences", [4, 6])
        
        # Track generated examples to prevent duplicates
        self._generated_examples: Set[str] = set()
        self.shared_duplicate_hashes = shared_duplicate_hashes
        self.duplicate_lock = duplicate_lock
        self.id_counter = id_counter
        
        # Token usage tracking
        self._token_usage = {
            'prompt_tokens': 0,
            'completion_tokens': 0,
            'total_tokens': 0,
            'api_calls': 0,
            'calls': []
        }
    
    def _track_token_usage(self, llm_instance=None, call_description=None):
        """Track token usage from the last LLM API call."""
        llm = llm_instance if llm_instance is not None else self.llm
        if hasattr(llm, 'get_last_usage'):
            usage = llm.get_last_usage()
            if usage:
                model = usage.get('model', 'unknown')
                prompt_tokens = usage.get('prompt_tokens', 0)
                completion_tokens = usage.get('completion_tokens', 0)
                total_tokens = usage.get('total_tokens', 0)
                
                self._token_usage['prompt_tokens'] += prompt_tokens
                self._token_usage['completion_tokens'] += completion_tokens
                self._token_usage['total_tokens'] += total_tokens
                self._token_usage['api_calls'] += 1
                
                call_info = {
                    'model': model,
                    'prompt_tokens': prompt_tokens,
                    'completion_tokens': completion_tokens,
                    'total_tokens': total_tokens,
                    'description': call_description or f"API call #{self._token_usage['api_calls']}"
                }
                self._token_usage['calls'].append(call_info)
    
    def _reset_token_usage(self):
        """Reset token usage tracking."""
        self._token_usage = {
            'prompt_tokens': 0,
            'completion_tokens': 0,
            'total_tokens': 0,
            'api_calls': 0,
            'calls': []
        }
    
    def _slugify_eq_scale(self, eq_scale: str) -> str:
        """Convert EQ scale name to a filesystem-safe slug."""
        slug = re.sub(r"[^a-z0-9]+", "_", eq_scale.lower())
        return slug.strip("_") or "eq_scale"
    
    def _generate_example_hash(self, scenario: Dict[str, Any], conversation: List[Dict[str, Any]]) -> str:
        """Generate a hash for an example to detect duplicates."""
        scenario_key = json.dumps({
            "title": scenario.get("title", ""),
            "context": scenario.get("context", ""),
            "description": scenario.get("description", "")
        }, sort_keys=True)
        
        conversation_key = json.dumps([
            {
                "sentence_number": s.get("sentence_number"),
                "speaker": s.get("speaker"),
                "text": s.get("text", "").strip()
            }
            for s in sorted(conversation, key=lambda x: x.get("sentence_number", 0))
        ], sort_keys=True)
        
        combined = f"{scenario_key}|||{conversation_key}"
        return hashlib.md5(combined.encode()).hexdigest()
    
    def _cleanup_failed_generation(self, output_path: Path):
        """Remove unfinished generation files when generation fails."""
        try:
            if output_path.exists():
                if output_path.is_dir():
                    shutil.rmtree(output_path)
                else:
                    output_path.unlink()
        except Exception:
            pass
    
    def _load_existing_example_hashes(self, output_root: Path, subscale_slug: str) -> Set[str]:
        """Load hashes of existing examples from the output directory."""
        existing_hashes = set()
        subscale_dir = output_root / "text_content" / subscale_slug
        
        if not subscale_dir.exists():
            return existing_hashes
        
        for json_file in subscale_dir.glob("*.json"):
            try:
                with open(json_file, 'r') as f:
                    data = json.load(f)
                    scenario = data.get("scenario", {})
                    conversation = data.get("conversation", [])
                    example_hash = self._generate_example_hash(scenario, conversation)
                    existing_hashes.add(example_hash)
            except Exception:
                continue
        
        return existing_hashes
    
    def _extract_diversity_context(self, output_root: Path, subscale_slug: str, max_examples: int = 20) -> Dict[str, Any]:
        """Extract topics, themes, names, and settings from existing examples."""
        context = {
            "topics": set(),
            "themes": set(),
            "names": set(),
            "settings": set(),
            "scenario_titles": []
        }
        
        subscale_dir = output_root / "text_content" / subscale_slug
        if not subscale_dir.exists():
            return context
        
        json_files = sorted([f for f in subscale_dir.glob("*.json")], key=lambda x: x.name, reverse=True)[:max_examples]
        
        for json_file in json_files:
            try:
                with open(json_file, 'r') as f:
                    data = json.load(f)
                    scenario = data.get("scenario", {})
                    
                    title = scenario.get("title", "").lower()
                    if title:
                        context["scenario_titles"].append(title)
                    
                    setting = scenario.get("context", "").lower()
                    if setting:
                        context["settings"].add(setting)
                    
                    name1 = scenario.get("speaker1_name", "").strip()
                    name2 = scenario.get("speaker2_name", "").strip()
                    if name1:
                        context["names"].add(name1)
                    if name2:
                        context["names"].add(name2)
            except Exception:
                continue
        
        return context
    
    def generate_scenario(self, eq_scale: str, scenario_type: Optional[str] = None, 
                         output_root: Optional[Path] = None) -> Dict[str, Any]:
        """Generate a scenario for the given EQ scale (prompts match generate_azure.py)."""
        import random
        scenario_types = self.config.get("generation", {}).get("scenario_types", [])
        scenario_type = scenario_type or (scenario_types[0] if scenario_types else "general")
        
        prompt = f"""Based on the EQ-i 2.0 emotional intelligence framework, generate a realistic scenario that tests the '{eq_scale}' scale.

EQ-i 2.0 Scale: {eq_scale}
Scenario Type: {scenario_type}

CRITICAL REQUIREMENTS FOR DIVERSITY:
1. Vary the setting - use diverse contexts: family dinners, coffee shops, grocery stores, parks, public transportation, community events, social gatherings, doctor's offices, school pickups, neighborhood interactions, online video calls, etc. NOT just office/workplace.
2. Include specific, vivid details: time of day, weather, specific objects/items mentioned, background sounds or activities, physical environment details
3. Create unique, memorable situations - avoid generic "workplace feedback" scenarios
4. Make the scenario feel like a real moment in someone's life, not an abstract test

Requirements:
1. The scenario should be realistic and relatable
2. It should clearly test the specified EQ scale
3. It should involve two speakers in a conversation with different genders
4. The conversation should naturally lead to 6 sentences total (3 per speaker)
5. Sentences 4 and 6 should be moments where emotional intelligence level (high vs low) can be clearly demonstrated through tone

Please provide:
- Scenario title
- Context/setting
- Brief description of the situation
- The two speakers' names, roles/relationships and genders (male/female)
- Speaker 1 persona (general, high EQ persona that should be reflected in all of speaker1's lines)
- Speaker 2 persona 1 (high EQ - emotionally intelligent response style)
- Speaker 2 persona 2 (low EQ - one distinct emotionally reactive response style)
- Speaker 2 persona 3 (low EQ - another distinct emotionally reactive response style)
- What EQ skill is being tested

The three Speaker 2 personas should represent: ONE high EQ persona (emotionally intelligent, warm, constructive) and TWO distinct low EQ personas (emotionally reactive, but with different characteristics - e.g., one defensive/sarcastic, one anxious/irritated). They should be distinct enough to lead to clearly different tones.

Format your response as JSON with keys: title, context, description, speaker1_name, speaker1_role, speaker1_gender, speaker1_persona, speaker2_name, speaker2_role, speaker2_gender, speaker2_persona_1, speaker2_persona_2, speaker2_persona_3, eq_skill_tested"""
        
        response = self.llm.generate(prompt)
        self._track_token_usage(call_description="Generate scenario")
        scenario = extract_json_from_response(response)
        
        if scenario is None:
            import random
            gender_combos = [("male", "female"), ("male", "male"), ("female", "female")]
            speaker1_gender, speaker2_gender = random.choice(gender_combos)
            scenario = {
                "raw_response": response,
                "title": "Generated Scenario",
                "speaker1_gender": speaker1_gender,
                "speaker2_gender": speaker2_gender,
                "speaker1_persona": "Calm, confident professional who responds thoughtfully and empathetically.",
                "speaker2_persona_1": "Emotionally intelligent counterpart who listens, validates feelings, and responds constructively.",
                "speaker2_persona_2": "Emotionally reactive counterpart who responds defensively, dismissively, or sarcastically.",
                "speaker2_persona_3": "Emotionally reactive counterpart who responds anxiously, irritably, or with frustration."
            }
        
        # Ensure required fields
        import random
        if "speaker1_gender" not in scenario:
            scenario["speaker1_gender"] = random.choice(["male", "female"])
        if "speaker2_gender" not in scenario:
            scenario["speaker2_gender"] = random.choice(["male", "female"])
        if "speaker1_name" not in scenario:
            scenario["speaker1_name"] = scenario.get("speaker1_role", "Speaker 1")
        if "speaker2_name" not in scenario:
            scenario["speaker2_name"] = scenario.get("speaker2_role", "Speaker 2")
        if "speaker1_persona" not in scenario:
            scenario["speaker1_persona"] = "Calm, confident professional who responds thoughtfully and empathetically."
        if "speaker2_persona_1" not in scenario:
            scenario["speaker2_persona_1"] = "Emotionally intelligent counterpart who listens, validates feelings, and responds constructively."
        if "speaker2_persona_2" not in scenario:
            scenario["speaker2_persona_2"] = "Emotionally reactive counterpart who responds defensively, dismissively, or sarcastically."
        if "speaker2_persona_3" not in scenario:
            scenario["speaker2_persona_3"] = "Emotionally reactive counterpart who responds anxiously, irritably, or with frustration."
        
        return scenario
    
    def generate_conversation(self, scenario: Dict[str, Any], eq_scale: str) -> List[Dict[str, Any]]:
        """Generate a conversation based on the scenario (prompts match generate_azure.py)."""
        prompt = f"""Based on the following scenario, generate a natural conversation between two speakers with exactly {self.num_sentences} sentences total.

Scenario:
Title: {scenario.get('title', 'N/A')}
Context: {scenario.get('context', 'N/A')}
Description: {scenario.get('description', 'N/A')}
Speaker 1: {scenario.get('speaker1_role', 'Speaker 1')}
Speaker 2: {scenario.get('speaker2_role', 'Speaker 2')}
EQ Scale: {eq_scale}

IMPORTANT - Speaker assignment pattern (MUST FOLLOW):
- Sentence 1: speaker1
- Sentence 2: speaker2
- Sentence 3: speaker1
- Sentence 4: speaker2 (this will have high/low EQ tone options)
- Sentence 5: speaker1
- Sentence 6: speaker2 (this will have high/low EQ tone options)

CRITICAL REQUIREMENTS FOR NATURAL CONVERSATION:
1. The conversation should feel like a REAL, SPONTANEOUS interaction - people talking naturally, not discussing emotional intelligence concepts
2. AVOID: Conversations that explicitly mention EQ skills, emotional intelligence terms, or sound like educational discussions
3. AVOID: Conversations that sound like role-plays, therapy sessions, or training exercises
4. DO: Create conversations that feel like real people in real situations - with natural language, casual expressions, realistic reactions
5. The EQ scale should be tested THROUGH the situation and responses, not by talking about it
6. Use natural, everyday language - people don't speak in perfectly structured sentences about their emotions
7. Include natural conversation elements: interruptions, incomplete thoughts, casual references, context-specific details from the scenario

Requirements:
1. Generate exactly {self.num_sentences} sentences
2. MUST follow the speaker pattern above (1,3,5 = speaker1; 2,4,6 = speaker2)
3. Make the conversation natural and realistic
4. Ensure sentences 4 and 6 (spoken by speaker2) are moments where emotional response/tone matters
5. The conversation should demonstrate the EQ scale being tested

Format as JSON array of objects, each with:
- speaker: "speaker1" or "speaker2" (MUST match the pattern above)
- sentence_number: 1-{self.num_sentences}
- text: the actual sentence
- context_note: brief note about the emotional context

Example format:
[
  {{"speaker": "speaker1", "sentence_number": 1, "text": "...", "context_note": "..."}},
  {{"speaker": "speaker2", "sentence_number": 2, "text": "...", "context_note": "..."}},
  {{"speaker": "speaker1", "sentence_number": 3, "text": "...", "context_note": "..."}},
  {{"speaker": "speaker2", "sentence_number": 4, "text": "...", "context_note": "..."}},
  {{"speaker": "speaker1", "sentence_number": 5, "text": "...", "context_note": "..."}},
  {{"speaker": "speaker2", "sentence_number": 6, "text": "...", "context_note": "..."}}
]"""
        
        response = self.llm.generate(prompt)
        self._track_token_usage(call_description="Generate conversation")
        conversation = extract_json_from_response(response)
        
        if conversation is None:
            conversation = []
            lines = response.split('\n')
            for i, line in enumerate(lines[:self.num_sentences], 1):
                speaker = "speaker1" if i in [1, 3, 5] else "speaker2"
                text = line.strip().lstrip('- ').strip()
                if text:
                    conversation.append({
                        "speaker": speaker,
                        "sentence_number": i,
                        "text": text,
                        "context_note": ""
                    })
        
        # Validate and fix speaker assignments
        for i, sent in enumerate(conversation, 1):
            expected_speaker = "speaker1" if i in [1, 3, 5] else "speaker2"
            if sent.get("speaker") != expected_speaker:
                sent["speaker"] = expected_speaker
        
        # Note: Pre-TTS filter (check_scenario_tone_appropriateness) is applied later
        # when we have tone descriptions, not at the conversation generation stage
        
        return conversation
    
    def generate_three_tone_descriptions(self, conversation: List[Dict[str, Any]], 
                                       sentence_num: int, speaker: str, 
                                       personas: List[str]) -> List[str]:
        """Generate three tone descriptions based on three personas."""
        sentence_data = next((s for s in conversation if s["sentence_number"] == sentence_num), None)
        if not sentence_data:
            raise ValueError(f"Sentence {sentence_num} not found in conversation")
        
        if len(personas) != 3:
            raise ValueError(f"Expected 3 personas, got {len(personas)}")
        
        context_sentences = [s for s in conversation if s["sentence_number"] < sentence_num]
        context_text = " ".join([s["text"] for s in context_sentences[-2:]]) if context_sentences else ""
        
        persona_context = "\n".join([f"Persona {i+1}: {p}" for i, p in enumerate(personas)])
        
        prompt = f"""Generate THREE different tone instruction sentences for this line, each based on a different persona. Each should be distinct and emotion-rich.

Sentence: "{sentence_data['text']}"
Context: "{context_text}"
Speaker: {speaker}
Personas:
{persona_context}

Requirements:
1. Generate ONE tone instruction for EACH persona (3 total).
2. Each tone should be ONE short sentence (<15 words) describing how to speak the line.
3. Use simple, concrete words (slow, fast, warm, defensive, anxious, sarcastic, etc.).
4. You may include one short non-verbal cue in brackets, e.g. "[soft laugh] speak warmly…".
5. Each tone should reflect the corresponding persona's characteristics.
6. Make tones DISTINCT and EMOTION-RICH - avoid neutral, flat, or monotone descriptions.
7. Vary the emotional intensity and characteristics between the three options.
8. No key=value strings—just natural-sounding instruction sentences.

Examples of emotion-rich tones:
- "Speak warmly and slowly with calm confidence and a reassuring tone."
- "[nervous laugh] speak fast and defensive with an anxious, sharp tone."
- "[sigh] speak in a dismissive, cold manner with a hint of irritation."

Return ONLY a JSON array with three tone instruction strings (one per persona, in order):
["tone for persona 1", "tone for persona 2", "tone for persona 3"]"""
        
        response = self.llm.generate(prompt)
        self._track_token_usage(call_description="Generate three tone descriptions")
        tones = extract_json_from_response(response)
        
        if not tones or not isinstance(tones, list) or len(tones) != 3:
            # Fallback: generate individually
            tones = []
            for persona in personas:
                tone = self.generate_tone_description(conversation, sentence_num, "varied", speaker, persona)
                tones.append(tone)
        
        # Clean up tones
        cleaned_tones = []
        for tone in tones:
            tone = str(tone).strip()
            if tone.startswith('"') and tone.endswith('"'):
                tone = tone[1:-1]
            if tone.startswith("'") and tone.endswith("'"):
                tone = tone[1:-1]
            cleaned_tones.append(tone)
        
        return cleaned_tones
    
    def select_best_high_low_eq(self, tones: List[str], personas: List[str], 
                                sentence_text: str, context: str = "") -> tuple:
        """Select the best high EQ and best low EQ from three tone-persona pairs (prompts match generate_azure.py)."""
        if len(tones) != 3 or len(personas) != 3:
            raise ValueError(f"Expected 3 tones and 3 personas, got {len(tones)} tones and {len(personas)} personas")
        
        pairs = "\n".join([f'{i+1}. Persona: "{personas[i]}" → Tone: "{tones[i]}"' for i in range(3)])
        prompt = f"""You are evaluating three tone instruction sentences and their corresponding personas. 
One represents HIGH EQ (emotionally intelligent), and two represent LOW EQ (emotionally reactive but distinct).

Sentence: "{sentence_text}"
Context: "{context}"

Three tone-persona pairs:
{pairs}

Task: Select the BEST high EQ option and the BEST low EQ option.

Criteria:
- High EQ should be: warm, sincere, calm, confident, appreciative, constructive, empathetic
- Low EQ should be: sarcastic, cold, defensive, anxious, irritated, dismissive, reactive
- Both selected options should be emotion-rich and clearly distinct
- Choose the low EQ option that best contrasts with the high EQ option

Return JSON with:
{{
  "best_high_eq": 1, 2, or 3 (the number of the best high EQ tone-persona pair)
  "best_low_eq": 1, 2, or 3 (the number of the best low EQ tone-persona pair, must be different from best_high_eq)
  "reasoning": "brief explanation of your selections"
}}"""
        
        response = self.llm.generate(prompt)
        self._track_token_usage(call_description="Select best high/low EQ personas")
        result = extract_json_from_response(response)
        
        if not result or "best_high_eq" not in result or "best_low_eq" not in result:
            return tones[0], tones[1], personas[0], personas[1], tones[2], personas[2]
        
        high_idx = result["best_high_eq"] - 1
        low_idx = result["best_low_eq"] - 1
        
        if high_idx < 0 or high_idx >= 3 or low_idx < 0 or low_idx >= 3 or high_idx == low_idx:
            return tones[0], tones[1], personas[0], personas[1], tones[2], personas[2]
        
        high_tone = tones[high_idx]
        low_tone = tones[low_idx]
        high_persona = personas[high_idx]
        low_persona = personas[low_idx]
        
        removed_idx = [i for i in range(3) if i != high_idx and i != low_idx][0]
        removed_tone = tones[removed_idx]
        removed_persona = personas[removed_idx]
        
        return high_tone, low_tone, high_persona, low_persona, removed_tone, removed_persona
    
    def generate_tone_description(self, conversation: List[Dict[str, Any]], sentence_num: int,
                                  eq_level: str, speaker: str, persona: str) -> str:
        """Generate a tone description for a sentence (prompts match generate_azure.py)."""
        sentence_data = next((s for s in conversation if s["sentence_number"] == sentence_num), None)
        if not sentence_data:
            raise ValueError(f"Sentence {sentence_num} not found in conversation")
        
        context_sentences = [s for s in conversation if s["sentence_number"] < sentence_num]
        context_text = " ".join([s["text"] for s in context_sentences[-2:]]) if context_sentences else ""
        
        prompt = f"""Generate a single concise instruction sentence that gpt-4o-mini-tts can follow.

Sentence: "{sentence_data['text']}"
Context: "{context_text}"
EQ Level: {eq_level}
Speaker: {speaker}
Persona: {persona}

Requirements:
1. Output ONE short sentence (<15 words) describing how to speak the line (e.g., "Speak warmly and slowly with calm confidence.").
2. Use simple, concrete words (slow, fast, warm, defensive, anxious, sarcastic, etc.).
3. You may include one short non-verbal cue in brackets, e.g. "[soft laugh] speak warmly…".
4. For HIGH EQ: reflect the persona's positive traits (warm, sincere, calm, confident, appreciative).
5. For LOW EQ: reflect the persona's negative traits (sarcastic, cold, defensive, anxious, irritated).
6. Speaker1 always uses their persona; speaker2 uses the high persona when EQ Level is high and the low persona when EQ Level is low.
7. No key=value strings—just a natural-sounding instruction sentence.

Examples:
- "Speak warmly and slowly with calm confidence and a reassuring tone."
- "[nervous laugh] speak fast and defensive with an anxious, sharp tone."

Return ONLY the one instruction sentence."""
        
        response = self.llm.generate(prompt)
        self._track_token_usage(call_description="Generate tone description")
        tone = (response or "").strip()
        for q in ('"', "'"):
            if tone.startswith(q) and tone.endswith(q) and len(tone) >= 2:
                tone = tone[1:-1]
        return tone or "Speak clearly and naturally."
    
    def generate_text_content(self, eq_scale: str, scenario_type: Optional[str] = None,
                                  output_dir: str = "./data",
                                  max_retries: int = 3) -> Optional[Dict[str, Any]]:
        """Generate all text content and save to JSON.
        
        Returns:
            Dictionary containing scenario, conversation, personas, tone_data, and metadata
            Returns None if generation fails after max_retries
        """
        output_root = Path(output_dir)
        output_root.mkdir(parents=True, exist_ok=True)
        
        subscale_slug = self._slugify_eq_scale(eq_scale)
        text_content_dir = output_root / "text_content" / subscale_slug
        text_content_dir.mkdir(parents=True, exist_ok=True)
        
        # Load existing example hashes
        existing_hashes = self._load_existing_example_hashes(output_root, subscale_slug)
        
        unique_output_path = None
        for attempt in range(max_retries):
            self._reset_token_usage()
            
            # Generate unique dataset ID
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            if self.id_counter:
                with self.id_counter["lock"]:
                    self.id_counter["value"] += 1
                    counter = self.id_counter["value"]
                dataset_id = f"{timestamp}_{counter:06d}_{uuid.uuid4().hex[:8]}"
            else:
                dataset_id = f"{timestamp}_{uuid.uuid4().hex[:12]}"
            
            unique_output_path = text_content_dir / f"{dataset_id}.json"
                
            # Step 1: Generate scenario
            scenario = self.generate_scenario(eq_scale, scenario_type, output_root)
            
            # Step 2: Generate conversation
            conversation = self.generate_conversation(scenario, eq_scale)
            
            # Check for duplicates
            example_hash = self._generate_example_hash(scenario, conversation)
            is_duplicate = False
            
            if example_hash in self._generated_examples:
                is_duplicate = True
            
            if not is_duplicate and example_hash in existing_hashes:
                is_duplicate = True
            
            if not is_duplicate and self.shared_duplicate_hashes is not None and self.duplicate_lock:
                with self.duplicate_lock:
                    if example_hash in self.shared_duplicate_hashes:
                        is_duplicate = True
                    else:
                        self.shared_duplicate_hashes.add(example_hash)
            
            if is_duplicate:
                if unique_output_path.exists():
                    self._cleanup_failed_generation(unique_output_path)
                    continue
            
            self._generated_examples.add(example_hash)
            
            # Step 3: Generate tone descriptions
            tone_data = {}
            speaker1_persona = scenario.get("speaker1_persona", "Calm, confident professional who responds thoughtfully and empathetically.")
            speaker2_persona_1 = scenario.get("speaker2_persona_1", "Emotionally intelligent counterpart who listens, validates feelings, and responds constructively.")
            speaker2_persona_2 = scenario.get("speaker2_persona_2", "Emotionally reactive counterpart who responds defensively, dismissively, or sarcastically.")
            speaker2_persona_3 = scenario.get("speaker2_persona_3", "Emotionally reactive counterpart who responds anxiously, irritably, or with frustration.")
            speaker2_personas = [speaker2_persona_1, speaker2_persona_2, speaker2_persona_3]
            
            scenario_context = scenario.get("context", "") + " " + scenario.get("description", "")
            
            for sentence_data in conversation:
                sentence_num = sentence_data["sentence_number"]
                speaker = sentence_data["speaker"]
                
                if sentence_num in self.tone_variation_sentences:
                    if speaker == "speaker1":
                        personas_for_tone = [speaker1_persona] * 3
                    else:
                        personas_for_tone = speaker2_personas
                    
                    three_tones = self.generate_three_tone_descriptions(
                        conversation, sentence_num, speaker, personas_for_tone
                    )
                    
                    context_sentences = [s for s in conversation if s["sentence_number"] < sentence_num]
                    context_text = " ".join([s["text"] for s in context_sentences[-2:]]) if context_sentences else ""
                    
                    high_tone, low_tone, high_persona, low_persona, removed_tone, removed_persona = self.select_best_high_low_eq(
                        three_tones, personas_for_tone, sentence_data["text"], context_text
                    )
                    
                    tone_data[sentence_num] = {
                        "high": high_tone,
                        "low": low_tone,
                        "high_persona": high_persona,
                        "low_persona": low_persona,
                        "removed_neutral_tone": removed_tone,
                        "removed_neutral_persona": removed_persona
                    }
                    
                    if sentence_num == 4:
                        final_speaker2_persona_high = high_persona
                        final_speaker2_persona_low = low_persona
                else:
                    persona_text = speaker1_persona if speaker == "speaker1" else speaker2_personas[0]
                    tone_desc = self.generate_tone_description(conversation, sentence_num, "high", speaker, persona_text)
                    tone_data[sentence_num] = {
                        "high": tone_desc
                    }
            
            # Prepare text content dictionary
            text_content = {
                "scenario": scenario,
                "conversation": conversation,
                "personas": {
                    "speaker1": speaker1_persona,
                    "speaker2": [speaker2_persona_1, speaker2_persona_2, speaker2_persona_3]
                },
                "tone_data": tone_data,
                "final_speaker2_persona_high": final_speaker2_persona_high if 'final_speaker2_persona_high' in locals() else speaker2_persona_1,
                "final_speaker2_persona_low": final_speaker2_persona_low if 'final_speaker2_persona_low' in locals() else speaker2_persona_2,
                "dataset_id": dataset_id,
                "subscale_slug": subscale_slug,
                "eq_scale": eq_scale,
                "token_usage": self._token_usage.copy()
            }
            
            # Save to JSON
            save_json(text_content, str(unique_output_path))
            return text_content
        
        return None


class AudioGenerator:
    """Generates audio files from text content JSON and creates final datasets."""
    
    def __init__(self, tts_provider: str = "openai",
                 audio_model_provider: Optional[str] = None,
                 config: Optional[Dict[str, Any]] = None,
                 shared_voice_tracker: Optional[Dict[str, Any]] = None,
                 shared_tts_provider: Optional[Any] = None):
        """Initialize the audio generator.
        
        Args:
            tts_provider: TTS provider name (e.g., "openai", "qwen3")
            audio_model_provider: Optional audio model provider for post-TTS filtering
            config: Configuration dictionary
            shared_voice_tracker: Shared dict for thread-safe voice tracking
            shared_tts_provider: Optional shared TTS provider instance
        """
        # Use shared TTS provider if provided
        if shared_tts_provider is not None:
            self.tts = shared_tts_provider
        else:
            tts_config = config.get("tts", {}).get("providers", {}).get(tts_provider, {}) if config else {}
            if shared_voice_tracker:
                tts_config["shared_voice_tracker"] = shared_voice_tracker
            self.tts = TTSFactory.create(tts_provider, tts_config)
        
        self.config = config or {}
        
        # Initialize post-TTS filter
        self.post_tts_filter = PostTTSFilter(
            audio_model_provider=audio_model_provider,
            llm_provider="openai",  # Post-TTS filter uses LLM
            config=config
        )
        
        # Get generation settings
        gen_config = self.config.get("generation", {})
        self.tone_variation_sentences = gen_config.get("tone_variation_sentences", [4, 6])
    
    def batch_generate_audio_from_text(self, text_contents: List[Tuple[str, Path, Dict[str, Any]]],
                                      output_dir: str = "./data",
                                      max_retries: int = 3,
                                      examples_per_batch: int = 8) -> List[Tuple[bool, Optional[Dict[str, Any]], str]]:
        """Batch generate audio files from multiple text contents.
        
        Processes examples in batches of 4 (32 audio files total per batch).
        After each batch, saves successful examples and retries failed ones in the next batch.
        
        Args:
            text_contents: List of (subscale_slug, json_path, text_content) tuples
            output_dir: Base output directory for final datasets
            max_retries: Maximum number of retries if post-TTS filter fails
        
        Returns:
            List of (success, dataset, subscale_slug) tuples
        """
        from src.models.tts_providers import Qwen3TTSProvider
        is_qwen3_tts = isinstance(self.tts, Qwen3TTSProvider)
        
        output_root = Path(output_dir)
        output_root.mkdir(parents=True, exist_ok=True)
        
        # Process the batch of examples provided (no retry logic here - handled at higher level)
        # examples_per_batch is passed for reference but we process all text_contents provided
        audio_files_per_example = 8
        
        results = []
        current_batch = text_contents  # Process all examples provided in this call
        
        print(f"\n  Processing {len(text_contents)} example(s) in this batch...")
        
        # Collect TTS requests for this batch
        batch_texts = []
        batch_output_paths = []
        batch_speakers = []
        batch_languages = []
        batch_instructs = []
        batch_example_mapping = []  # Maps audio index to example index in current_batch
        
        for batch_example_idx, (subscale_slug, json_path, text_content) in enumerate(current_batch):
            scenario = text_content["scenario"]
            conversation = text_content["conversation"]
            tone_data = text_content["tone_data"]
            dataset_id = text_content["dataset_id"]
            
            # Create output directory
            unique_output_path = output_root / subscale_slug / dataset_id
            unique_output_path.mkdir(parents=True, exist_ok=True)
            audio_output_path = unique_output_path / "audio"
            audio_output_path.mkdir(parents=True, exist_ok=True)
            
            # Get speaker genders
            speaker1_gender = scenario.get("speaker1_gender", "male")
            speaker2_gender = scenario.get("speaker2_gender", "female")
            
            # Reset voice assignments for this example
            if hasattr(self.tts, "reset_voice_assignments"):
                self.tts.reset_voice_assignments()
            
            # Assign voices
            speaker1_voice = self.tts.get_voice_for_speaker("speaker1", speaker1_gender)
            speaker2_voice = self.tts.get_voice_for_speaker("speaker2", speaker2_gender)
            
            # Collect TTS requests for this example
            sorted_conversation = sorted(conversation, key=lambda x: x.get("sentence_number", 0))
            audio_counter = 1
            batch_metadata = []
            
            for sentence_data in sorted_conversation:
                sentence_num = sentence_data["sentence_number"]
                text = sentence_data["text"]
                speaker = sentence_data["speaker"]
                speaker_voice = speaker1_voice if speaker == "speaker1" else speaker2_voice
                
                # tone_data keys are strings, convert sentence_num to string for lookup
                tone_info = tone_data.get(str(sentence_num), {})
                
                if sentence_num in self.tone_variation_sentences:
                    high_tone_desc = tone_info.get("high", "")
                    low_tone_desc = tone_info.get("low", "")
                    
                    # High EQ - ensure we use the correct instruction
                    audio_filename_high = f"{audio_counter:02d}.mp3"
                    audio_counter += 1
                    audio_path_high = audio_output_path / audio_filename_high
                    batch_texts.append(text)
                    batch_output_paths.append(str(audio_path_high))
                    batch_speakers.append(speaker_voice)
                    batch_languages.append("English")
                    batch_instructs.append(high_tone_desc if high_tone_desc else "")
                    batch_metadata.append((sentence_num, speaker, "high", high_tone_desc, str(audio_path_high)))
                    batch_example_mapping.append(batch_example_idx)
                    
                    # Low EQ - ensure we use the correct instruction
                    audio_filename_low = f"{audio_counter:02d}.mp3"
                    audio_counter += 1
                    audio_path_low = audio_output_path / audio_filename_low
                    batch_texts.append(text)
                    batch_output_paths.append(str(audio_path_low))
                    batch_speakers.append(speaker_voice)
                    batch_languages.append("English")
                    batch_instructs.append(low_tone_desc if low_tone_desc else "")
                    batch_metadata.append((sentence_num, speaker, "low", low_tone_desc, str(audio_path_low)))
                    batch_example_mapping.append(batch_example_idx)
                else:
                    # For non-variation sentences, use "high" tone description
                    tone_desc = tone_info.get("high", "")
                    audio_filename = f"{audio_counter:02d}.mp3"
                    audio_counter += 1
                    audio_path = audio_output_path / audio_filename
                    batch_texts.append(text)
                    batch_output_paths.append(str(audio_path))
                    batch_speakers.append(speaker_voice)
                    batch_languages.append("English")
                    batch_instructs.append(tone_desc if tone_desc else "")
                    batch_metadata.append((sentence_num, speaker, "high", tone_desc, str(audio_path)))
                    batch_example_mapping.append(batch_example_idx)
            
            # Store metadata for this example
            text_content["_batch_metadata"] = batch_metadata
            text_content["_unique_output_path"] = str(unique_output_path)
            text_content["_audio_output_path"] = str(audio_output_path)
            text_content["_speaker1_voice"] = speaker1_voice
            text_content["_speaker2_voice"] = speaker2_voice
            text_content["_audio_already_generated"] = True  # Flag to skip audio generation
        
        # Generate audio for this batch
        if is_qwen3_tts and len(batch_texts) > 0:
            print(f"  Generating {len(batch_texts)} audio files for batch...")
            try:
                self.tts.batch_synthesize(
                    texts=batch_texts,
                    output_paths=batch_output_paths,
                    speakers=batch_speakers,
                    languages=batch_languages,
                    instructs=batch_instructs
                )
                print(f"  ✓ Audio generation completed for batch")
            except Exception as e:
                print(f"  ✗ Audio generation failed for batch: {e}")
                import traceback
                traceback.print_exc()
                # Mark all examples in this batch as failed
                for subscale_slug, _, _ in current_batch:
                    results.append((False, None, subscale_slug))
                # Return early - retry logic is handled at higher level
                return results
        
        # Process each example in this batch to apply filters and create metadata
        for batch_example_idx, (subscale_slug, json_path, text_content) in enumerate(current_batch):
            dataset = self.generate_audio_from_text(
                text_content=text_content,
                output_dir=str(output_root),
                max_retries=max_retries
            )
            
            if dataset is not None:
                results.append((True, dataset, subscale_slug))
                print(f"  ✓ Example {batch_example_idx + 1} ({text_content['dataset_id']}) completed")
            else:
                # Example failed - clean up any generated audio files and CUDA memory
                unique_output_path = text_content.get("_unique_output_path")
                if unique_output_path:
                    try:
                        import shutil
                        output_path = Path(unique_output_path)
                        if output_path.exists():
                            shutil.rmtree(output_path)
                            print(f"  🗑️  Cleaned up failed example output: {unique_output_path}")
                    except Exception as e:
                        print(f"  ⚠️  Warning: Failed to clean up {unique_output_path}: {e}")
                
                # Clear CUDA cache for failed example
                try:
                    import torch
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                except:
                    pass
                
                # Example failed - return failure result (retry logic handled at higher level)
                results.append((False, None, subscale_slug))
                print(f"  ✗ Example {batch_example_idx + 1} ({text_content['dataset_id']}) failed")
        
        # Clear CUDA cache after processing entire batch to free memory
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.synchronize()
        except:
            pass
        
        print(f"\n  ✓ Batch processed. {sum(1 for r in results if r[0])} successful, {sum(1 for r in results if not r[0])} failed")
        return results
    
    def generate_audio_from_text(self, text_content: Dict[str, Any],
                                 output_dir: str = "./data",
                                 max_retries: int = 3) -> Optional[Dict[str, Any]]:
        """Generate audio files from text content and create final dataset.
        
        Args:
            text_content: Dictionary containing scenario, conversation, personas, tone_data
            output_dir: Base output directory for final datasets
            max_retries: Maximum number of retries if post-TTS filter fails
        
        Returns:
            Complete dataset dictionary if successful, None otherwise
        """
        output_root = Path(output_dir)
        output_root.mkdir(parents=True, exist_ok=True)
        
        scenario = text_content["scenario"]
        conversation = text_content["conversation"]
        personas = text_content["personas"]
        tone_data = text_content["tone_data"]
        dataset_id = text_content["dataset_id"]
        subscale_slug = text_content["subscale_slug"]
        eq_scale = text_content["eq_scale"]
        
        # Create output directory
        unique_output_path = output_root / subscale_slug / dataset_id
        unique_output_path.mkdir(parents=True, exist_ok=True)
        audio_output_path = unique_output_path / "audio"
        audio_output_path.mkdir(parents=True, exist_ok=True)
        
        # Get speaker genders and names
        speaker1_gender = scenario.get("speaker1_gender", "male")
        speaker2_gender = scenario.get("speaker2_gender", "female")
        speaker1_name = scenario.get("speaker1_name", scenario.get("speaker1_role", "Speaker 1"))
        speaker2_name = scenario.get("speaker2_name", scenario.get("speaker2_role", "Speaker 2"))
        
        # Reset voice assignments for this example
        if hasattr(self.tts, "reset_voice_assignments"):
            self.tts.reset_voice_assignments()
        
        # Assign voices
            speaker1_voice = self.tts.get_voice_for_speaker("speaker1", speaker1_gender)
            speaker2_voice = self.tts.get_voice_for_speaker("speaker2", speaker2_gender)
            
        # Check if using Qwen3-TTS for batch generation
        from src.models.tts_providers import Qwen3TTSProvider
        is_qwen3_tts = isinstance(self.tts, Qwen3TTSProvider)
        
        # Check if audio files were already generated (e.g., by vLLM batch processing)
        # This happens when generate_audio.py pre-generates all audio in one batch
        audio_already_generated = text_content.get("_audio_already_generated", False)
        if audio_already_generated:
            # Use pre-generated audio paths from batch metadata
            batch_metadata = text_content.get("_batch_metadata", [])
            sorted_conversation = sorted(conversation, key=lambda x: x.get("sentence_number", 0))
            audio_files = []
            
            # Debug: Print batch_metadata to verify structure
            if not batch_metadata:
                print(f"  ⚠️  Warning: No batch_metadata found for {dataset_id}")
                shutil.rmtree(unique_output_path)
                return None
            
            for sentence_data in sorted_conversation:
                sentence_num = sentence_data["sentence_number"]
                text = sentence_data["text"]
                speaker = sentence_data["speaker"]
                
                if sentence_num in self.tone_variation_sentences:
                    # Find high and low audio paths from batch metadata
                    high_path = next((meta[4] for meta in batch_metadata if meta[0] == sentence_num and meta[2] == "high"), None)
                    low_path = next((meta[4] for meta in batch_metadata if meta[0] == sentence_num and meta[2] == "low"), None)
                    
                    # Convert to Path objects for existence check
                    high_path_obj = Path(high_path) if high_path else None
                    low_path_obj = Path(low_path) if low_path else None
                    
                    if high_path and low_path and high_path_obj and low_path_obj and high_path_obj.exists() and low_path_obj.exists():
                        # Post-TTS filter
                        audio_filter_result = self.post_tts_filter.check_audio_distinguishability(
                            str(high_path_obj), str(low_path_obj), text
                        )
                        
                        if not audio_filter_result.get("overall_pass", False):
                            # Clean up and return None
                            print(f"  ⚠️  Post-TTS filter failed for sentence {sentence_num}")
                            shutil.rmtree(unique_output_path)
                            return None
                        
                        high_tone_desc = next((meta[3] for meta in batch_metadata if meta[0] == sentence_num and meta[2] == "high"), "")
                        low_tone_desc = next((meta[3] for meta in batch_metadata if meta[0] == sentence_num and meta[2] == "low"), "")
                        
                        audio_files.append({
                            "sentence_number": sentence_num,
                            "speaker": speaker,
                            "text": text,
                            "eq_level": "high",
                            "audio_path": str(high_path_obj),
                            "tone_description": high_tone_desc
                        })
                        audio_files.append({
                            "sentence_number": sentence_num,
                            "speaker": speaker,
                            "text": text,
                            "eq_level": "low",
                            "audio_path": str(low_path_obj),
                            "tone_description": low_tone_desc
                        })
                    else:
                        # Audio files missing, cannot proceed
                        print(f"  ⚠️  Warning: Missing audio files for sentence {sentence_num}")
                        print(f"      high_path: {high_path}, exists: {high_path_obj.exists() if high_path_obj else False}")
                        print(f"      low_path: {low_path}, exists: {low_path_obj.exists() if low_path_obj else False}")
                        print(f"      batch_metadata entries for sentence {sentence_num}: {[m for m in batch_metadata if m[0] == sentence_num]}")
                        shutil.rmtree(unique_output_path)
                        return None
                else:
                    # For non-tone-variation sentences, find the audio path
                    # Try to find by sentence number (should match first occurrence)
                    audio_path = next((meta[4] for meta in batch_metadata if meta[0] == sentence_num), None)
                    tone_desc = next((meta[3] for meta in batch_metadata if meta[0] == sentence_num), "")
                    
                    audio_path_obj = Path(audio_path) if audio_path else None
                    
                    if audio_path and audio_path_obj and audio_path_obj.exists():
                        audio_files.append({
                            "sentence_number": sentence_num,
                            "speaker": speaker,
                            "text": text,
                            "eq_level": "high",
                            "audio_path": str(audio_path_obj),
                            "tone_description": tone_desc
                        })
                    else:
                        # Audio file missing, cannot proceed
                        print(f"  ⚠️  Warning: Missing audio file for sentence {sentence_num}")
                        print(f"      path: {audio_path}, exists: {audio_path_obj.exists() if audio_path_obj else False}")
                        print(f"      batch_metadata entries for sentence {sentence_num}: {[m for m in batch_metadata if m[0] == sentence_num]}")
                        shutil.rmtree(unique_output_path)
                        return None
            
            # Skip to metadata creation since audio is already generated
        else:
            # Generate audio files
            audio_files = []
            audio_counter = 1
            sorted_conversation = sorted(conversation, key=lambda x: x.get("sentence_number", 0))
            
            if is_qwen3_tts:
                # Batch generation for Qwen3-TTS
                batch_texts = []
                batch_output_paths = []
                batch_speakers = []
                batch_languages = []
                batch_instructs = []
                batch_metadata = []
                
                for sentence_data in sorted_conversation:
                    sentence_num = sentence_data["sentence_number"]
                    text = sentence_data["text"]
                    speaker = sentence_data["speaker"]
                    speaker_voice = speaker1_voice if speaker == "speaker1" else speaker2_voice
                    
                    # tone_data keys are strings, convert sentence_num to string for lookup
                    tone_info = tone_data.get(str(sentence_num), {})
                    
                    if sentence_num in self.tone_variation_sentences:
                        high_tone_desc = tone_info.get("high", "")
                        low_tone_desc = tone_info.get("low", "")
                        
                        # High EQ
                        audio_filename_high = f"{audio_counter:02d}.mp3"
                        audio_counter += 1
                        audio_path_high = audio_output_path / audio_filename_high
                        batch_texts.append(text)
                        batch_output_paths.append(str(audio_path_high))
                        batch_speakers.append(speaker_voice)
                        batch_languages.append("English")
                        batch_instructs.append(high_tone_desc if high_tone_desc else "")
                        batch_metadata.append((sentence_num, speaker, "high", high_tone_desc, str(audio_path_high)))
                        
                        # Low EQ
                        audio_filename_low = f"{audio_counter:02d}.mp3"
                        audio_counter += 1
                        audio_path_low = audio_output_path / audio_filename_low
                        batch_texts.append(text)
                        batch_output_paths.append(str(audio_path_low))
                        batch_speakers.append(speaker_voice)
                        batch_languages.append("English")
                        batch_instructs.append(low_tone_desc if low_tone_desc else "")
                        batch_metadata.append((sentence_num, speaker, "low", low_tone_desc, str(audio_path_low)))
                    else:
                        tone_desc = tone_info.get("high", "")
                        audio_filename = f"{audio_counter:02d}.mp3"
                        audio_counter += 1
                        audio_path = audio_output_path / audio_filename
                        batch_texts.append(text)
                        batch_output_paths.append(str(audio_path))
                        batch_speakers.append(speaker_voice)
                        batch_languages.append("English")
                        batch_instructs.append(tone_desc if tone_desc else "")
                        batch_metadata.append((sentence_num, speaker, "high", tone_desc, str(audio_path)))
                
                # Perform batch synthesis
                self.tts.batch_synthesize(
                    texts=batch_texts,
                    output_paths=batch_output_paths,
                    speakers=batch_speakers,
                    languages=batch_languages,
                    instructs=batch_instructs
                )
                
                # Process results and apply post-TTS filters
                all_passed = True
                for sentence_data in sorted_conversation:
                    sentence_num = sentence_data["sentence_number"]
                    text = sentence_data["text"]
                    speaker = sentence_data["speaker"]
                    
                    if sentence_num in self.tone_variation_sentences:
                        # Find high and low audio paths
                        high_path = next((meta[4] for meta in batch_metadata if meta[0] == sentence_num and meta[2] == "high"), None)
                        low_path = next((meta[4] for meta in batch_metadata if meta[0] == sentence_num and meta[2] == "low"), None)
                        
                        if high_path and low_path:
                            # Post-TTS filter
                            audio_filter_result = self.post_tts_filter.check_audio_distinguishability(
                                high_path, low_path, text
                            )
                            
                            if not audio_filter_result.get("overall_pass", False):
                                all_passed = False
                                break
                            
                            high_tone_desc = next((meta[3] for meta in batch_metadata if meta[0] == sentence_num and meta[2] == "high"), "")
                            low_tone_desc = next((meta[3] for meta in batch_metadata if meta[0] == sentence_num and meta[2] == "low"), "")
                            
                            audio_files.append({
                                "sentence_number": sentence_num,
                                "speaker": speaker,
                                "text": text,
                                "eq_level": "high",
                                "audio_path": high_path,
                                "tone_description": high_tone_desc
                            })
                            audio_files.append({
                                "sentence_number": sentence_num,
                                "speaker": speaker,
                                "text": text,
                                "eq_level": "low",
                                "audio_path": low_path,
                                "tone_description": low_tone_desc
                            })
                    else:
                        audio_path = next((meta[4] for meta in batch_metadata if meta[0] == sentence_num), None)
                        tone_desc = next((meta[3] for meta in batch_metadata if meta[0] == sentence_num), "")
                        
                        if audio_path:
                            audio_files.append({
                                "sentence_number": sentence_num,
                                "speaker": speaker,
                                "text": text,
                                "eq_level": "high",
                                "audio_path": audio_path,
                                "tone_description": tone_desc
                            })
                
                if not all_passed:
                    shutil.rmtree(unique_output_path)
                    return None
            else:
                # Sequential generation for non-Qwen3-TTS
                print(f"  [Audio] Generating audio for example {dataset_id} ({len(sorted_conversation)} sentences)...")
                for sentence_data in sorted_conversation:
                    sentence_num = sentence_data["sentence_number"]
                    text = sentence_data["text"]
                    speaker = sentence_data["speaker"]
                    speaker_voice = speaker1_voice if speaker == "speaker1" else speaker2_voice
                    
                    # tone_data keys are strings, convert sentence_num to string for lookup
                    tone_info = tone_data.get(str(sentence_num), {})
                    
                    if sentence_num in self.tone_variation_sentences:
                        high_tone_desc = tone_info.get("high", "")
                        low_tone_desc = tone_info.get("low", "")
                        
                        # Generate high EQ audio
                        audio_filename_high = f"{audio_counter:02d}.mp3"
                        audio_counter += 1
                        audio_path_high = audio_output_path / audio_filename_high
                        print(f"  [Audio] Sentence {sentence_num} ({speaker}) -> {audio_filename_high} (high EQ)")
                        self.tts.synthesize(
                            text,
                            str(audio_path_high),
                            voice=speaker_voice,
                            speaker_voice=speaker_voice,
                            instructions=high_tone_desc
                        )
                        
                        # Generate low EQ audio
                        audio_filename_low = f"{audio_counter:02d}.mp3"
                        audio_counter += 1
                        audio_path_low = audio_output_path / audio_filename_low
                        print(f"  [Audio] Sentence {sentence_num} ({speaker}) -> {audio_filename_low} (low EQ)")
                        self.tts.synthesize(
                            text,
                            str(audio_path_low),
                            voice=speaker_voice,
                            speaker_voice=speaker_voice,
                            instructions=low_tone_desc
                        )
                        
                        # Post-TTS filter
                        audio_filter_result = self.post_tts_filter.check_audio_distinguishability(
                            str(audio_path_high), str(audio_path_low), text
                        )
                        
                        if not audio_filter_result.get("overall_pass", False):
                            # Clean up and return None
                            shutil.rmtree(unique_output_path)
                            return None
                        
                        audio_files.append({
                            "sentence_number": sentence_num,
                            "speaker": speaker,
                            "text": text,
                            "eq_level": "high",
                            "audio_path": str(audio_path_high),
                            "tone_description": high_tone_desc
                        })
                        audio_files.append({
                            "sentence_number": sentence_num,
                            "speaker": speaker,
                            "text": text,
                            "eq_level": "low",
                            "audio_path": str(audio_path_low),
                            "tone_description": low_tone_desc
                        })
                    else:
                        tone_desc = tone_info.get("high", "")
                        audio_filename = f"{audio_counter:02d}.mp3"
                        audio_counter += 1
                        audio_path = audio_output_path / audio_filename
                        print(f"  [Audio] Sentence {sentence_num} ({speaker}) -> {audio_filename} (high)")
                        self.tts.synthesize(
                            text,
                            str(audio_path),
                            voice=speaker_voice,
                            speaker_voice=speaker_voice,
                            instructions=tone_desc
                        )
                        
                        audio_files.append({
                            "sentence_number": sentence_num,
                            "speaker": speaker,
                            "text": text,
                            "eq_level": "high",
                            "audio_path": str(audio_path),
                            "tone_description": tone_desc
                        })
            
            # if not all_passed:
            #     shutil.rmtree(unique_output_path)
            #     return None
        
        # All filters passed! Save metadata
        final_speaker2_persona_high = text_content.get("final_speaker2_persona_high", personas["speaker2"][0])
        final_speaker2_persona_low = text_content.get("final_speaker2_persona_low", personas["speaker2"][1])
        
        simplified_scenario = {
            "title": scenario.get("title", ""),
            "context": scenario.get("context", ""),
            "description": scenario.get("description", ""),
            "speaker1_name": speaker1_name,
            "speaker1_role": scenario.get("speaker1_role", ""),
            "speaker1_gender": speaker1_gender,
            "speaker1_persona": personas["speaker1"],
            "speaker1_voice": speaker1_voice,
            "speaker2_name": speaker2_name,
            "speaker2_role": scenario.get("speaker2_role", ""),
            "speaker2_gender": speaker2_gender,
            "speaker2_persona_1": personas["speaker2"][0],
            "speaker2_persona_2": personas["speaker2"][1],
            "speaker2_persona_3": personas["speaker2"][2],
            "speaker2_persona_high": final_speaker2_persona_high,
            "speaker2_persona_low": final_speaker2_persona_low,
            "speaker2_voice": speaker2_voice,
            "eq_skill_tested": eq_scale
        }
        
        simplified_conversation = [
            {
                "speaker": s["speaker"],
                "sentence_number": s["sentence_number"],
                "text": s["text"]
            }
            for s in conversation
        ]
        
        timestamp = dataset_id.split('_')[0] + '_' + dataset_id.split('_')[1] if '_' in dataset_id else dataset_id
        
        dataset = {
            "scenario": simplified_scenario,
            "conversation": simplified_conversation,
            "eq_scale": eq_scale,
            "audio_files": audio_files,
            "generation_metadata": {
                "timestamp": timestamp,
                "dataset_id": dataset_id,
                "subscale_slug": subscale_slug,
                "output_path": str(unique_output_path),
                "audio_files_count": len(audio_files)
            }
        }
        
        metadata_path = unique_output_path / "metadata.json"
        save_json(dataset, str(metadata_path))
        
        return dataset
