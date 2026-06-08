"""Data generation pipeline for SpeechEQ."""
import json
import re
import shutil
import hashlib
import uuid
import threading
import random
from typing import Dict, List, Any, Optional, Set
from pathlib import Path
from src.models.llm_providers import LLMFactory
from src.models.tts_providers import TTSFactory
from src.data_generation.filters import PreTTSFilter, PostTTSFilter
from src.utils.helpers import extract_json_from_response, save_json


class SpeechEQGenerator:
    """Main generator for SpeechEQ data."""
    
    def __init__(self, llm_provider: str = "openai", tts_provider: str = "openai",
                 audio_model_provider: Optional[str] = None,
                 config: Optional[Dict[str, Any]] = None,
                 shared_voice_tracker: Optional[Dict[str, Any]] = None,
                 shared_duplicate_hashes: Optional[Set[str]] = None,
                 duplicate_lock: Optional[threading.Lock] = None,
                 id_counter: Optional[Dict[str, Any]] = None,
                 shared_tts_provider: Optional[Any] = None):
        """Initialize the generator with specified providers.
        
        Args:
            shared_voice_tracker: Shared dict with 'voice_usage_count' and 'lock' for thread-safe voice tracking
            shared_duplicate_hashes: Shared set of example hashes for duplicate detection across threads
            duplicate_lock: Lock for thread-safe access to shared_duplicate_hashes
            id_counter: Shared dict with 'lock' and 'value' for generating unique dataset IDs
            shared_tts_provider: Optional shared TTS provider instance (for parallel workers with local models)
        """
        self.llm = LLMFactory.create(llm_provider, config.get("llm", {}).get("providers", {}).get(llm_provider, {}) if config else None)
        
        # Use shared TTS provider if provided (for parallel workers with local models)
        if shared_tts_provider is not None:
            self.tts = shared_tts_provider
        else:
            # Pass shared voice tracker to TTS provider if available
            tts_config = config.get("tts", {}).get("providers", {}).get(tts_provider, {}) if config else {}
            if shared_voice_tracker:
                tts_config["shared_voice_tracker"] = shared_voice_tracker
            self.tts = TTSFactory.create(tts_provider, tts_config)
        
        self.config = config or {}
        
        # Initialize filters
        self.pre_tts_filter = PreTTSFilter(llm_provider=llm_provider, config=config)
        self.post_tts_filter = PostTTSFilter(
            audio_model_provider=audio_model_provider,
            llm_provider=llm_provider,
            config=config
        )
        
        # Get generation settings
        gen_config = self.config.get("generation", {})
        self.num_sentences = gen_config.get("num_sentences", 6)
        self.num_speakers = gen_config.get("num_speakers", 2)
        self.tone_variation_sentences = gen_config.get("tone_variation_sentences", [4, 6])
        
        # Track generated examples to prevent duplicates (local + shared)
        self._generated_examples: Set[str] = set()
        self.shared_duplicate_hashes = shared_duplicate_hashes
        self.duplicate_lock = duplicate_lock
        self.id_counter = id_counter
        
        # Token usage tracking for OpenAI API auditing
        self._token_usage = {
            'prompt_tokens': 0,
            'completion_tokens': 0,
            'total_tokens': 0,
            'api_calls': 0,
            'calls': []  # List of individual API calls with details
        }
    
    def _track_token_usage(self, llm_instance=None, call_description=None):
        """Track token usage from the last LLM API call.
        
        Args:
            llm_instance: Optional LLM instance to check. If None, uses self.llm
            call_description: Optional description of what this API call was for
        """
        llm = llm_instance if llm_instance is not None else self.llm
        if hasattr(llm, 'get_last_usage'):
            usage = llm.get_last_usage()
            if usage:
                model = usage.get('model', 'unknown')
                prompt_tokens = usage.get('prompt_tokens', 0)
                completion_tokens = usage.get('completion_tokens', 0)
                total_tokens = usage.get('total_tokens', 0)
                
                # Add to totals
                self._token_usage['prompt_tokens'] += prompt_tokens
                self._token_usage['completion_tokens'] += completion_tokens
                self._token_usage['total_tokens'] += total_tokens
                self._token_usage['api_calls'] += 1
                
                # Store individual call details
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
        slug = re.sub(r"[^a-z0-9]+", "_", eq_scale.lower())
        return slug.strip("_") or "eq_scale"
    
    def _generate_example_hash(self, scenario: Dict[str, Any], conversation: List[Dict[str, Any]]) -> str:
        """Generate a hash for an example to detect duplicates."""
        # Create a canonical representation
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
                    print(f"  🗑️  Cleaned up failed generation: {output_path}")
                else:
                    output_path.unlink()
                    print(f"  🗑️  Cleaned up failed generation file: {output_path}")
        except Exception as e:
            print(f"  ⚠️  Warning: Failed to clean up {output_path}: {e}")
    
    def _extract_diversity_context(self, output_root: Path, subscale_slug: str, max_examples: int = 20) -> Dict[str, Any]:
        """Extract topics, themes, names, and settings from existing examples to improve diversity."""
        context = {
            "topics": set(),
            "themes": set(),
            "names": set(),
            "settings": set(),
            "scenario_titles": []
        }
        
        subscale_dir = output_root / subscale_slug
        if not subscale_dir.exists():
            return context
        
        # Load metadata from existing examples
        example_dirs = sorted([d for d in subscale_dir.iterdir() if d.is_dir() and not d.name.startswith('batch_')], 
                             key=lambda x: x.name, reverse=True)[:max_examples]
        
        for example_dir in example_dirs:
            metadata_path = example_dir / "metadata.json"
            if metadata_path.exists():
                try:
                    with open(metadata_path, 'r') as f:
                        metadata = json.load(f)
                        scenario = metadata.get("scenario", {})
                        
                        # Extract title
                        title = scenario.get("title", "").lower()
                        if title:
                            context["scenario_titles"].append(title)
                        
                        # Extract setting/context
                        setting = scenario.get("context", "").lower()
                        if setting:
                            context["settings"].add(setting)
                        
                        # Extract names
                        name1 = scenario.get("speaker1_name", "").strip()
                        name2 = scenario.get("speaker2_name", "").strip()
                        if name1:
                            context["names"].add(name1)
                        if name2:
                            context["names"].add(name2)
                        
                        # Extract topics/themes from title and description
                        description = scenario.get("description", "").lower()
                        combined_text = f"{title} {description}"
                        
                        # Common words to extract as topics
                        common_topics = ["art", "pie", "cake", "food", "work", "project", "meeting", 
                                        "party", "gift", "money", "time", "help", "plan", "decision"]
                        for topic in common_topics:
                            if topic in combined_text:
                                context["topics"].add(topic)
                        
                        # Extract key phrases (2-3 word combinations that might repeat)
                        words = combined_text.split()
                        for i in range(len(words) - 1):
                            phrase = f"{words[i]} {words[i+1]}"
                            if len(phrase) > 5:  # Only meaningful phrases
                                context["themes"].add(phrase)
                except Exception:
                    continue
        
        return context
    
    def generate_scenario(self, eq_scale: str, scenario_type: Optional[str] = None, 
                         output_root: Optional[Path] = None) -> Dict[str, Any]:
        """Step 1: Generate a scenario based on EQ-i 2.0 theory."""
        scenario_types = self.config.get("generation", {}).get("scenario_types", [])
        scenario_type = scenario_type or (scenario_types[0] if scenario_types else "general")
        
        # Extract diversity context from existing examples
        diversity_context = None
        if output_root:
            subscale_slug = self._slugify_eq_scale(eq_scale)
            diversity_context = self._extract_diversity_context(output_root, subscale_slug)
        
        # Build diversity avoidance section
        diversity_avoidance = ""
        if diversity_context:
            if diversity_context["topics"]:
                topics_list = ", ".join(sorted(list(diversity_context["topics"]))[:10])
                diversity_avoidance += f"\n6. AVOID REPEATING THESE TOPICS that have been overused: {topics_list}\n"
            
            if diversity_context["names"] and len(diversity_context["names"]) > 5:
                names_list = ", ".join(sorted(list(diversity_context["names"]))[:15])
                diversity_avoidance += f"7. AVOID USING THESE NAMES that have been used frequently: {names_list}\n   Use different, diverse names from various cultural backgrounds.\n"
            
            if diversity_context["scenario_titles"]:
                recent_titles = diversity_context["scenario_titles"][:5]
                diversity_avoidance += f"8. AVOID SCENARIOS SIMILAR TO THESE RECENT ONES:\n"
                for title in recent_titles:
                    diversity_avoidance += f"   - {title}\n"
                diversity_avoidance += "   Create something completely different in topic, setting, and situation.\n"
        
        prompt = f"""Based on the EQ-i 2.0 emotional intelligence framework, generate a realistic scenario that tests the '{eq_scale}' scale.

EQ-i 2.0 Scale: {eq_scale}
Scenario Type: {scenario_type}

CRITICAL REQUIREMENTS FOR DIVERSITY:
1. Vary the setting - use diverse contexts: family dinners, coffee shops, grocery stores, parks, public transportation, community events, social gatherings, doctor's offices, school pickups, neighborhood interactions, online video calls, gyms, libraries, farmers markets, community centers, etc. NOT just office/workplace.
2. Include specific, vivid details: time of day, weather, specific objects/items mentioned, background sounds or activities, physical environment details
3. Create unique, memorable situations - avoid generic "workplace feedback" scenarios
4. Make the scenario feel like a real moment in someone's life, not an abstract test
5. GENDER DIVERSITY: Vary the gender combinations of the two speakers. Use different combinations:
   - Two males (e.g., two friends, colleagues, family members)
   - Two females (e.g., two friends, colleagues, family members)
   - One male and one female (e.g., friends, colleagues, family members, partners)
   DO NOT default to always using one male and one female. This diversity is critical for the dataset.
{diversity_avoidance}
CRITICAL: Avoid repetitive themes, topics, or similar scenarios. Be creative and explore different situations, relationships, and contexts. If you notice you're generating something similar to common patterns (like "splitting food items", "art-related discussions", etc.), choose a completely different direction.

EQ-i 2.0 Scale: {eq_scale}
Scenario Type: {scenario_type}

CRITICAL REQUIREMENTS FOR DIVERSITY:
1. Vary the setting - use diverse contexts: family dinners, coffee shops, grocery stores, parks, public transportation, community events, social gatherings, doctor's offices, school pickups, neighborhood interactions, online video calls, etc. NOT just office/workplace.
2. Include specific, vivid details: time of day, weather, specific objects/items mentioned, background sounds or activities, physical environment details
3. Create unique, memorable situations - avoid generic "workplace feedback" scenarios
4. Make the scenario feel like a real moment in someone's life, not an abstract test
5. GENDER DIVERSITY: Vary the gender combinations of the two speakers. Use different combinations:
   - Two males (e.g., two friends, colleagues, family members)
   - Two females (e.g., two friends, colleagues, family members)
   - One male and one female (e.g., friends, colleagues, family members, partners)
   DO NOT default to always using one male and one female. This diversity is critical for the dataset.

Requirements:
1. The scenario should be realistic and relatable
2. It should clearly test the specified EQ scale
3. It should involve two speakers in a conversation. IMPORTANT: Vary the gender combinations - use different combinations across scenarios:
   - Two males
   - Two females  
   - One male and one female
   This diversity is important for the dataset. Do NOT always default to one male and one female.
4. The conversation should naturally lead to 6 sentences total (3 per speaker)
5. Sentences 4 and 6 should be moments where emotional intelligence level (high vs low) can be clearly demonstrated through tone

Please provide:
- Scenario title
- Context/setting
- Brief description of the situation
- The two speakers' names, roles/relationships and genders (male/female). Vary the gender combinations - do not always use one male and one female.
- Speaker 1 persona (general, high EQ persona that should be reflected in all of speaker1's lines)
- Speaker 2 persona 1 (high EQ - emotionally intelligent response style)
- Speaker 2 persona 2 (low EQ - one distinct emotionally reactive response style)
- Speaker 2 persona 3 (low EQ - another distinct emotionally reactive response style)
- What EQ skill is being tested

The three Speaker 2 personas should represent: ONE high EQ persona (emotionally intelligent, warm, constructive) and TWO distinct low EQ personas (emotionally reactive, but with different characteristics - e.g., one defensive/sarcastic, one anxious/irritated). They should be distinct enough to lead to clearly different tones.

Format your response as JSON with keys: title, context, description, speaker1_name, speaker1_role, speaker1_gender, speaker1_persona, speaker2_name, speaker2_role, speaker2_gender, speaker2_persona_1, speaker2_persona_2, speaker2_persona_3, eq_skill_tested"""
        
        response = self.llm.generate(prompt)
        self._track_token_usage(call_description="Generate scenario")
        # Try to extract JSON from response
        scenario = extract_json_from_response(response)
        if scenario is None:
            # Fallback: create a structured dict from the response
            # Randomly assign genders for diversity (not always male/female)
            gender_combos = [
                ("male", "female"),
                ("male", "male"),
                ("female", "female")
            ]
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
        
        # Ensure genders, names, and personas are set
        # Only set defaults if not present, don't force specific combinations
        if "speaker1_gender" not in scenario:
            scenario["speaker1_gender"] = random.choice(["male", "female"])
        if "speaker2_gender" not in scenario:
            # Allow any combination - don't force different genders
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
        """Step 2: Generate the conversation that fits the EQ scale."""
#         prompt = f"""Based on the following scenario, generate a natural conversation between two speakers with exactly {self.num_sentences} sentences total.

# Scenario:
# Title: {scenario.get('title', 'N/A')}
# Context: {scenario.get('context', 'N/A')}
# Description: {scenario.get('description', 'N/A')}
# Speaker 1: {scenario.get('speaker1_role', 'Speaker 1')}
# Speaker 2: {scenario.get('speaker2_role', 'Speaker 2')}
# EQ Scale: {eq_scale}

# IMPORTANT - Speaker assignment pattern (MUST FOLLOW):
# - Sentence 1: speaker1
# - Sentence 2: speaker2
# - Sentence 3: speaker1
# - Sentence 4: speaker2 (this will have high/low EQ tone options)
# - Sentence 5: speaker1
# - Sentence 6: speaker2 (this will have high/low EQ tone options)

# CRITICAL REQUIREMENTS FOR NATURAL CONVERSATION:
# 1. The conversation should feel like a REAL, SPONTANEOUS interaction - people talking naturally, not discussing emotional intelligence concepts
# 2. AVOID: Conversations that explicitly mention EQ skills, emotional intelligence terms, or sound like educational discussions
# 3. AVOID: Conversations that sound like role-plays, therapy sessions, or training exercises
# 4. DO: Create conversations that feel like real people in real situations - with natural language, casual expressions, realistic reactions
# 5. The EQ scale should be tested THROUGH the situation and responses, not by talking about it
# 6. Use natural, everyday language - people don't speak in perfectly structured sentences about their emotions
# 7. Include natural conversation elements: interruptions, incomplete thoughts, casual references, context-specific details from the scenario

# Requirements:
# 1. Generate exactly {self.num_sentences} sentences
# 2. MUST follow the speaker pattern above (1,3,5 = speaker1; 2,4,6 = speaker2)
# 3. Make the conversation natural and realistic
# 4. Ensure sentences 4 and 6 (spoken by speaker2) are moments where emotional response/tone matters
# 5. The conversation should demonstrate the EQ scale being tested

# Format as JSON array of objects, each with:
# - speaker: "speaker1" or "speaker2" (MUST match the pattern above)
# - sentence_number: 1-{self.num_sentences}
# - text: the actual sentence
# - context_note: brief note about the emotional context

# Example format:
# [
#   {{"speaker": "speaker1", "sentence_number": 1, "text": "...", "context_note": "..."}},
#   {{"speaker": "speaker2", "sentence_number": 2, "text": "...", "context_note": "..."}},
#   {{"speaker": "speaker1", "sentence_number": 3, "text": "...", "context_note": "..."}},
#   {{"speaker": "speaker2", "sentence_number": 4, "text": "...", "context_note": "..."}},
#   {{"speaker": "speaker1", "sentence_number": 5, "text": "...", "context_note": "..."}},
#   {{"speaker": "speaker2", "sentence_number": 6, "text": "...", "context_note": "..."}}
# ]"""

        prompt = f"""Based on the following scenario, generate a natural conversation between two speakers with exactly {self.num_sentences} sentences total.

Scenario:
Title: {scenario.get('title', 'N/A')}
Context: {scenario.get('context', 'N/A')}
Description: {scenario.get('description', 'N/A')}
Speaker 1: {scenario.get('speaker1_role', 'Speaker 1')}
Speaker 2: {scenario.get('speaker2_role', 'Speaker 2')}
EQ Scale to Test: {eq_scale}

CRITICAL ROLE ASSIGNMENTS:
1. SPEAKER 1 (The Stimulus):
   - Role: The Provocateur / Context Setter.
   - Constraint: Speaker 1 must NOT demonstrate the EQ trait. They must provide the challenge, question, temptation, or stressor that requires Speaker 2 to react.
   - Tone: Neutral, demanding, oblivious, or inquisitive (depending on scenario).

2. SPEAKER 2 (The Subject):
   - Role: The Responder.
   - Constraint: This is the ONLY character whose EQ is being tested. Their responses (specifically sentences 4 and 6) must demonstrate the presence (or absence) of the target EQ trait.

SENTENCE-BY-SENTENCE LOGIC:
- Sentence 1 (Speaker 1): Sets the immediate scene or asks the initial question.
- Sentence 2 (Speaker 2): Acknowledges the situation naturally.
- Sentence 3 (Speaker 1): THE TRIGGER. Speaker 1 applies pressure, asks a difficult question, or creates the specific moment that requires the EQ trait to handle.
- Sentence 4 (Speaker 2): THE TEST. Speaker 2 reacts. (This is where the high/low EQ differentiation will happen later).
- Sentence 5 (Speaker 1): Reacts to Speaker 2's previous statement (pushing back or accepting).
- Sentence 6 (Speaker 2): THE CONCLUSION. Speaker 2 solidifies their stance.

NATURALNESS GUIDELINES:
1. NO "Therapy Talk": Do not use words like "boundaries," "self-regard," "empathy," or "support." Show, don't tell.
2. Spontaneous: Use casual phrasing, interruptions, or incomplete thoughts if appropriate.
3. Subtext: The EQ should be clear through their *behavior* and *decisions*, not their vocabulary.

Output Requirements:
1. Generate exactly {self.num_sentences} sentences.
2. Follow strict S1 -> S2 -> S1 -> S2 -> S1 -> S2 pattern.
3. Format as JSON array.

Example format:
[
  {{"speaker": "speaker1", "sentence_number": 1, "text": "...", "context_note": "Sets context"}},
  {{"speaker": "speaker2", "sentence_number": 2, "text": "...", "context_note": "Natural reply"}},
  {{"speaker": "speaker1", "sentence_number": 3, "text": "...", "context_note": "Applies pressure/trigger"}},
  {{"speaker": "speaker2", "sentence_number": 4, "text": "...", "context_note": "Demonstrates EQ trait"}},
  {{"speaker": "speaker1", "sentence_number": 5, "text": "...", "context_note": "Follow up"}},
  {{"speaker": "speaker2", "sentence_number": 6, "text": "...", "context_note": "Reinforces EQ trait"}}
]"""
        
        response = self.llm.generate(prompt)
        self._track_token_usage(call_description="Generate conversation")
        # Extract JSON from response
        conversation = extract_json_from_response(response)
        if conversation is None:
            # Fallback parsing with correct pattern
            conversation = []
            lines = response.split('\n')
            for i, line in enumerate(lines[:self.num_sentences], 1):
                # Enforce pattern: 1,3,5 = speaker1; 2,4,6 = speaker2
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
        for sent in conversation:
            sentence_num = sent["sentence_number"]
            # Enforce pattern: 1,3,5 = speaker1; 2,4,6 = speaker2
            correct_speaker = "speaker1" if sentence_num in [1, 3, 5] else "speaker2"
            if sent["speaker"] != correct_speaker:
                print(f"  ⚠ Correcting speaker for sentence {sentence_num}: {sent['speaker']} -> {correct_speaker}")
                sent["speaker"] = correct_speaker
        
        return conversation
    
    def generate_tone_description(self, conversation: List[Dict[str, Any]], 
                                   sentence_num: int, eq_level: str,
                                   speaker: str, persona: str) -> str:
        """Generate TTS-friendly tone description focusing on emotional variance, grounded in persona."""
        sentence_data = next((s for s in conversation if s["sentence_number"] == sentence_num), None)
        if not sentence_data:
            raise ValueError(f"Sentence {sentence_num} not found in conversation")
        
        # Get context sentences
        context_sentences = [s for s in conversation if s["sentence_number"] < sentence_num]
        context_text = " ".join([s["text"] for s in context_sentences[-2:]]) if context_sentences else ""
        
#         prompt = f"""Generate a single concise instruction sentence that gpt-4o-mini-tts can follow.

# Sentence: "{sentence_data['text']}"
# Context: "{context_text}"
# EQ Level: {eq_level}
# Speaker: {speaker}
# Persona: {persona}

# Requirements:
# 1. Output ONE short sentence (<15 words) describing how to speak the line (e.g., "Speak warmly and slowly with calm confidence.").
# 2. Use simple, concrete words (slow, fast, warm, defensive, anxious, sarcastic, etc.).
# 3. You may include one short non-verbal cue in brackets, e.g. "[soft laugh] speak warmly…".
# 4. For HIGH EQ: reflect the persona's positive traits (warm, sincere, calm, confident, appreciative).
# 5. For LOW EQ: reflect the persona's negative traits (sarcastic, cold, defensive, anxious, irritated).
# 6. Speaker1 always uses their persona; speaker2 uses the high persona when EQ Level is high and the low persona when EQ Level is low.
# 7. No key=value strings—just a natural-sounding instruction sentence.

# Examples:
# - "Speak warmly and slowly with calm confidence and a reassuring tone."
# - "[nervous laugh] speak fast and defensive with an anxious, sharp tone."

# Return ONLY the one instruction sentence."""
        prompt = f"""You are an expert Voice Director for an AI text-to-speech engine. Your goal is to generate a concise "stage direction" that captures the exact subtext and acoustic delivery required for a specific line of dialogue.

**Inputs:**
* **Sentence:** "{sentence_data['text']}"
* **Context:** "{context_text}"
* **Target EQ Level:** {eq_level} (High = constructive/regulated; Low = destructive/unregulated)
* **Speaker Role:** {speaker}
* **Persona Traits:** {persona}

**Logic for Tone Selection:**
1.  **Analyze the Subtext:** Read the Sentence and Context. What is the character *actually* feeling?
2.  **Apply Persona & EQ:**
    * If **Speaker1**: Always apply their defined Persona Traits.
    * If **Speaker2** AND **EQ is High**: Apply positive Persona traits (Warm, steady, empathetic, melodic).
    * If **Speaker2** AND **EQ is Low**: Apply negative Persona traits (Sharp, flat, shaky, rushed, aggressive).

**Output Requirements:**
1.  **Format:** A single imperative sentence (<15 words).
2.  **Formula:** [Optional Non-Verbal] + "Speak" + [Acoustic Quality] + "with" + [Specific Emotion].
    * *Acoustic Qualities:* Fast, slow, quiet, loud, breathy, deep, shaky, monotone, melodic.
    * *Specific Emotions:* NOT generic (happy/sad). Use specific terms: pleading, commanding, dismissive, awe-struck, guarded.
3.  **Strict Constraint:** Return ONLY the instruction sentence. No labels.

**Examples:**
* "[sigh] Speak slowly and softly with exhausted resignation."
* "Speak rapidly and loudly with frantic panic."
* "[soft chuckle] Speak warmly and melodically with sincere appreciation."
* "Speak flatly and quickly with cold sarcasm."

**Your Instruction:**"""
        
        response = self.llm.generate(prompt)
        self._track_token_usage(call_description="Generate tone description")
        # Extract just the tone instruction (remove any extra text)
        tone = response.strip()
        # Remove quotes if present
        if tone.startswith('"') and tone.endswith('"'):
            tone = tone[1:-1]
        if tone.startswith("'") and tone.endswith("'"):
            tone = tone[1:-1]
        
        return tone
    
    def generate_three_tone_descriptions(self, conversation: List[Dict[str, Any]], 
                                       sentence_num: int, speaker: str, 
                                       personas: List[str]) -> List[str]:
        """Generate three tone descriptions based on three personas."""
        sentence_data = next((s for s in conversation if s["sentence_number"] == sentence_num), None)
        if not sentence_data:
            raise ValueError(f"Sentence {sentence_num} not found in conversation")
        
        if len(personas) != 3:
            raise ValueError(f"Expected 3 personas, got {len(personas)}")
        
        # Get context sentences
        context_sentences = [s for s in conversation if s["sentence_number"] < sentence_num]
        context_text = " ".join([s["text"] for s in context_sentences[-2:]]) if context_sentences else ""
        
        # For speaker2, use all three personas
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
            # Fallback: generate individually based on each persona
            print(f"    Warning: Failed to parse 3 tones, generating individually from personas...")
            tones = []
            for persona in personas:
                # Use a generic EQ level since we're using personas directly
                tone = self.generate_tone_description(conversation, sentence_num, "varied", speaker, persona)
                tones.append(tone)
        
        # Clean up tones (remove quotes, etc.)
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
        """Select the best high EQ and best low EQ from three tone-persona pairs.
        
        Assumes: personas[0] is high EQ, personas[1] and personas[2] are two distinct low EQ.
        
        Returns:
            (high_tone, low_tone): The selected tones
            (high_persona, low_persona): The corresponding personas
            (removed_tone, removed_persona): The tone and persona that were not selected
        """
        if len(tones) != 3 or len(personas) != 3:
            raise ValueError(f"Expected 3 tones and 3 personas, got {len(tones)} tones and {len(personas)} personas")
        
        prompt = f"""You are evaluating three tone instruction sentences and their corresponding personas. 
One represents HIGH EQ (emotionally intelligent), and two represent LOW EQ (emotionally reactive but distinct).

Sentence: "{sentence_text}"
Context: "{context}"

Three tone-persona pairs:
1. Persona: "{personas[0]}" → Tone: "{tones[0]}"
2. Persona: "{personas[1]}" → Tone: "{tones[1]}"
3. Persona: "{personas[2]}" → Tone: "{tones[2]}"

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
            # Fallback: use persona 1 as high, persona 2 as low
            print(f"    Warning: Failed to parse high/low selection, using default (persona 1=high, persona 2=low)...")
            return tones[0], tones[1], personas[0], personas[1], tones[2], personas[2]
        
        high_idx = result["best_high_eq"] - 1  # Convert to 0-based
        low_idx = result["best_low_eq"] - 1
        
        if high_idx < 0 or high_idx >= 3 or low_idx < 0 or low_idx >= 3 or high_idx == low_idx:
            # Invalid indices, use default
            print(f"    Warning: Invalid high/low indices (high={high_idx+1}, low={low_idx+1}), using default...")
            return tones[0], tones[1], personas[0], personas[1], tones[2], personas[2]
        
        # Return selected tones and personas
        high_tone = tones[high_idx]
        low_tone = tones[low_idx]
        high_persona = personas[high_idx]
        low_persona = personas[low_idx]
        
        # Find the removed one
        removed_idx = [i for i in range(3) if i != high_idx and i != low_idx][0]
        removed_tone = tones[removed_idx]
        removed_persona = personas[removed_idx]
        
        print(f"    Selected high EQ: {high_tone} (persona: {high_persona[:50]}...)")
        print(f"    Selected low EQ: {low_tone} (persona: {low_persona[:50]}...)")
        print(f"    Not selected: {removed_tone} (persona: {removed_persona[:50]}...)")
        
        return high_tone, low_tone, high_persona, low_persona, removed_tone, removed_persona
    
    def _assign_high_low_eq(self, tone1: str, tone2: str, persona1: str, 
                           persona2: str, sentence_text: str, 
                           scenario_context: str) -> tuple:
        """Determine which tone/persona is high EQ vs low EQ based on persona alignment.
        
        Returns:
            (high_eq_tone, low_eq_tone, high_eq_persona, low_eq_persona)
        """
        prompt = f"""You are evaluating two emotion-rich tone instructions and their personas. Determine which one aligns better with HIGH EQ (emotionally intelligent) vs LOW EQ (emotionally reactive) based on the personas and scenario.

Sentence: "{sentence_text}"
Scenario Context: "{scenario_context}"

Option 1:
- Persona: "{persona1}"
- Tone: "{tone1}"

Option 2:
- Persona: "{persona2}"
- Tone: "{tone2}"

Analyze which tone-persona pair better matches:
- High EQ: warm, sincere, calm, confident, appreciative, constructive, empathetic
- Low EQ: sarcastic, cold, defensive, anxious, irritated, dismissive, reactive

Return JSON:
{{
  "high_eq_option": 1 or 2,
  "low_eq_option": 1 or 2,
  "reasoning": "brief explanation"
}}"""
        
        response = self.llm.generate(prompt)
        self._track_token_usage(call_description="Assign high/low EQ to tone options")
        result = extract_json_from_response(response)
        
        if not result or "high_eq_option" not in result or "low_eq_option" not in result:
            # Fallback: assign option1 as high, option2 as low
            print(f"    Warning: Failed to parse high/low assignment, using default...")
            return tone1, tone2, persona1, persona2
        
        high_idx = result["high_eq_option"] - 1  # Convert to 0-based
        low_idx = result["low_eq_option"] - 1
        
        tones = [tone1, tone2]
        personas = [persona1, persona2]
        if high_idx in [0, 1] and low_idx in [0, 1] and high_idx != low_idx:
            print(f"    Assigned high EQ: {tones[high_idx]} (persona: {personas[high_idx][:50]}...)")
            print(f"    Assigned low EQ: {tones[low_idx]} (persona: {personas[low_idx][:50]}...)")
            return tones[high_idx], tones[low_idx], personas[high_idx], personas[low_idx]
        else:
            # Invalid assignment, use default
            print(f"    Warning: Invalid high/low assignment, using default...")
            return tone1, tone2, persona1, persona2
    
    def generate_speech(self, text: str, output_path: str, speaker: str, 
                       speaker_gender: Optional[str] = None,
                       tone_description: Optional[str] = None,
                       voice: Optional[str] = None) -> str:
        """Generate speech using TTS with appropriate voice and tone."""
        # Use provided voice, or get appropriate voice for speaker
        if voice is None:
            if hasattr(self.tts, 'get_voice_for_speaker'):
                voice = self.tts.get_voice_for_speaker(speaker, speaker_gender)
            else:
                voice = "alloy"  # Default
        
        audio_path = self.tts.synthesize(
            text,
            output_path,
            voice=voice,
            speaker_voice=voice,
            instructions=tone_description
        )
        return audio_path
    
    def _load_existing_example_hashes(self, output_root: Path, subscale_slug: str) -> Set[str]:
        """Load hashes of existing examples from the output directory to prevent duplicates."""
        existing_hashes = set()
        subscale_dir = output_root / subscale_slug
        
        if not subscale_dir.exists():
            return existing_hashes
        
        # Scan all existing dataset directories
        for dataset_dir in subscale_dir.iterdir():
            if dataset_dir.is_dir():
                metadata_path = dataset_dir / "metadata.json"
                if metadata_path.exists():
                    try:
                        with open(metadata_path, 'r') as f:
                            existing_dataset = json.load(f)
                            scenario = existing_dataset.get("scenario", {})
                            conversation = existing_dataset.get("conversation", [])
                            example_hash = self._generate_example_hash(scenario, conversation)
                            existing_hashes.add(example_hash)
                    except Exception as e:
                        # Skip corrupted metadata files
                        continue
        
        return existing_hashes
    
    def generate_complete_dataset(self, eq_scale: str, scenario_type: Optional[str] = None,
                                  output_dir: str = "./data",
                                  max_retries: int = 3,
                                  defer_tts: bool = False) -> Optional[Dict[str, Any]]:
        """Generate complete dataset with filters: scenario, conversation, personas, tones, and audio."""
        output_root = Path(output_dir)
        output_root.mkdir(parents=True, exist_ok=True)
        
        from datetime import datetime
        
        subscale_slug = self._slugify_eq_scale(eq_scale)
        
        # Load existing example hashes to prevent duplicates
        existing_hashes = self._load_existing_example_hashes(output_root, subscale_slug)
        
        print(f"\n{'='*60}")
        print(f"Generating dataset for EQ scale: {eq_scale}")
        print(f"Output directory root: {output_root}")
        print(f"{'='*60}\n")
        
        unique_output_path = None  # Track last attempt's path for cleanup
        for attempt in range(max_retries):
            print(f"\n--- Attempt {attempt + 1}/{max_retries} ---\n")
            # Reset token usage tracking for this attempt
            self._reset_token_usage()
            # Reset voice assignment cache per attempt (CRITICAL: each example needs independent assignments)
            # This ensures speaker assignments are fresh for each example, not shared across examples
            if hasattr(self.tts, "reset_voice_assignments"):
                self.tts.reset_voice_assignments()
            
            # Generate unique dataset ID (thread-safe)
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            if self.id_counter:
                # Use shared counter for uniqueness across threads
                with self.id_counter["lock"]:
                    self.id_counter["value"] += 1
                    counter = self.id_counter["value"]
                dataset_id = f"{timestamp}_{counter:06d}_{uuid.uuid4().hex[:8]}"
            else:
                # Fallback: use UUID for uniqueness
                dataset_id = f"{timestamp}_{uuid.uuid4().hex[:12]}"
            unique_output_path = output_root / subscale_slug / dataset_id
            unique_output_path.mkdir(parents=True, exist_ok=True)
            audio_output_path = unique_output_path / "audio"
            audio_output_path.mkdir(parents=True, exist_ok=True)
                
            # Step 1: Generate scenario
            print("Step 1: Generating scenario...")
            scenario = self.generate_scenario(eq_scale, scenario_type, output_root)
            print(f"  ✓ Scenario: {scenario.get('title', 'N/A')}")
            
            # Step 2: Generate conversation
            print("Step 2: Generating conversation...")
            conversation = self.generate_conversation(scenario, eq_scale)
            print(f"  ✓ Generated {len(conversation)} sentences")
            
            # Check for duplicates (both in-memory, shared across threads, and existing files)
            example_hash = self._generate_example_hash(scenario, conversation)
            is_duplicate = False
            
            # Check local set
            if example_hash in self._generated_examples:
                is_duplicate = True
            
            # Check existing files (before checking shared set to avoid adding then removing)
            if not is_duplicate and example_hash in existing_hashes:
                is_duplicate = True
            
            # Check shared set (thread-safe) and add if not duplicate
            if not is_duplicate and self.shared_duplicate_hashes is not None and self.duplicate_lock:
                with self.duplicate_lock:
                    if example_hash in self.shared_duplicate_hashes:
                        is_duplicate = True
                    else:
                        # Add to shared set immediately to prevent other threads from generating same
                        self.shared_duplicate_hashes.add(example_hash)
            
            if is_duplicate:
                print(f"  ⚠️  Duplicate example detected, retrying...")
                self._cleanup_failed_generation(unique_output_path)
                # Remove from shared set if we added it (shouldn't happen, but be safe)
                if self.shared_duplicate_hashes is not None and self.duplicate_lock:
                    with self.duplicate_lock:
                        self.shared_duplicate_hashes.discard(example_hash)
                continue
            
            # Add to local set
            self._generated_examples.add(example_hash)
            
            # Step 3: Generate tone descriptions for all sentences
            print("Step 3: Generating tone descriptions for all sentences...")
            tone_data = {}
            
            speaker1_persona = scenario.get("speaker1_persona", "Calm, confident professional who responds thoughtfully and empathetically.")
            # Get three personas for speaker 2
            speaker2_persona_1 = scenario.get("speaker2_persona_1", "Emotionally intelligent counterpart who listens, validates feelings, and responds constructively.")
            speaker2_persona_2 = scenario.get("speaker2_persona_2", "Emotionally reactive counterpart who responds defensively, dismissively, or sarcastically.")
            speaker2_persona_3 = scenario.get("speaker2_persona_3", "Emotionally reactive counterpart who responds anxiously, irritably, or with frustration.")
            speaker2_personas = [speaker2_persona_1, speaker2_persona_2, speaker2_persona_3]
            
            # Store scenario context for tone assignment
            scenario_context = scenario.get("context", "") + " " + scenario.get("description", "")
            
            for sentence_data in conversation:
                sentence_num = sentence_data["sentence_number"]
                speaker = sentence_data["speaker"]
                
                # For sentences 4 and 6, generate three tones from three personas, select best high/low EQ
                if sentence_num in self.tone_variation_sentences:
                    print(f"  Processing sentence {sentence_num} (generating 3 tones from 3 personas, selecting best high/low EQ)...")
                    if speaker == "speaker1":
                        # Speaker1 only has one persona, so create 3 variations
                        personas_for_tone = [speaker1_persona] * 3
                    else:
                        # Speaker2 has three personas
                        personas_for_tone = speaker2_personas
                    
                    # Generate three tone options based on three personas
                    three_tones = self.generate_three_tone_descriptions(
                        conversation, sentence_num, speaker, personas_for_tone
                    )
                    
                    # Get context for filtering
                    context_sentences = [s for s in conversation if s["sentence_number"] < sentence_num]
                    context_text = " ".join([s["text"] for s in context_sentences[-2:]]) if context_sentences else ""
                    
                    # Select the best high EQ and best low EQ from the three options
                    high_tone, low_tone, high_persona, low_persona, removed_tone, removed_persona = self.select_best_high_low_eq(
                        three_tones, personas_for_tone, sentence_data["text"], context_text
                    )
                    
                    tone_data[sentence_num] = {
                        "high": high_tone,
                        "low": low_tone,
                        "high_persona": high_persona,
                        "low_persona": low_persona,
                        "removed_neutral_tone": removed_tone,  # Keep for reference
                        "removed_neutral_persona": removed_persona  # Keep for reference
                    }
                    
                    # Store final personas for metadata (use sentence 4's personas as reference)
                    if sentence_num == 4:
                        final_speaker2_persona_high = high_persona
                        final_speaker2_persona_low = low_persona
                else:
                    # For other sentences, generate one tone (high EQ default)
                    print(f"  Processing sentence {sentence_num}...")
                    # For non-variation sentences, use speaker1 persona or first speaker2 persona
                    persona_text = speaker1_persona if speaker == "speaker1" else speaker2_personas[0]
                    tone_desc = self.generate_tone_description(conversation, sentence_num, "high", speaker, persona_text)
                    tone_data[sentence_num] = {
                        "high": tone_desc
                    }
            
            # Step 4: Generate audio for all sentences
            print("\nStep 4: Generating audio...")
            audio_files = []
            all_passed = True
            audio_counter = 1
            
            # Get speaker genders and names from scenario
            speaker1_gender = scenario.get("speaker1_gender", "male")
            speaker2_gender = scenario.get("speaker2_gender", "female")
            speaker1_name = scenario.get("speaker1_name", scenario.get("speaker1_role", "Speaker 1"))
            speaker2_name = scenario.get("speaker2_name", scenario.get("speaker2_role", "Speaker 2"))
            
            # Assign voices to speakers (consistent per speaker)
            print(f"  Assigning voices: speaker1 (gender='{speaker1_gender}') -> {speaker1_name}, speaker2 (gender='{speaker2_gender}') -> {speaker2_name}")
            speaker1_voice = self.tts.get_voice_for_speaker("speaker1", speaker1_gender)
            speaker2_voice = self.tts.get_voice_for_speaker("speaker2", speaker2_gender)
            
            print(f"  Voice assignments: {speaker1_name} ({speaker1_gender}) -> {speaker1_voice}, {speaker2_name} ({speaker2_gender}) -> {speaker2_voice}")
            
            # Check if using Qwen3-TTS for batch generation
            is_qwen3_tts = isinstance(self.tts, type(self.tts)) and hasattr(self.tts, 'batch_synthesize')
            # More reliable check: check the class name
            from src.models.tts_providers import Qwen3TTSProvider
            is_qwen3_tts = isinstance(self.tts, Qwen3TTSProvider)
            use_vllm_tts = is_qwen3_tts and hasattr(self.tts, 'use_vllm') and self.tts.use_vllm
            
            if is_qwen3_tts:
                # Batch generation for Qwen3-TTS
                print("  Using batch generation for Qwen3-TTS...")
                batch_texts = []
                batch_output_paths = []
                batch_speakers = []
                batch_languages = []
                batch_instructs = []
                batch_metadata = []  # Store metadata for each item: (sentence_num, speaker, eq_level, tone_desc, audio_path)
                
                # Sort conversation by sentence_number to ensure correct order
                sorted_conversation = sorted(conversation, key=lambda x: x.get("sentence_number", 0))
                
                # Collect all audio generation requests in order
                for sentence_data in sorted_conversation:
                    sentence_num = sentence_data["sentence_number"]
                    text = sentence_data["text"]
                    speaker = sentence_data["speaker"]
                    speaker_gender = speaker1_gender if speaker == "speaker1" else speaker2_gender
                    speaker_voice = speaker1_voice if speaker == "speaker1" else speaker2_voice
                    
                    # Get tone description for this sentence
                    tone_info = tone_data.get(sentence_num, {})
                    
                    # For sentences 4 and 6, generate both high and low EQ versions
                    if sentence_num in self.tone_variation_sentences:
                        high_tone_desc = tone_info.get("high", "")
                        low_tone_desc = tone_info.get("low", "")
                        
                        # Add high EQ to batch
                        audio_filename_high = f"{audio_counter:02d}.mp3"
                        audio_counter += 1
                        audio_path_high = audio_output_path / audio_filename_high
                        batch_texts.append(text)
                        batch_output_paths.append(str(audio_path_high))
                        batch_speakers.append(speaker_voice)
                        batch_languages.append("English")
                        batch_instructs.append(high_tone_desc if high_tone_desc else "")
                        batch_metadata.append((sentence_num, speaker, "high", high_tone_desc, str(audio_path_high)))
                        
                        # Add low EQ to batch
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
                        # For other sentences, generate one version with tone description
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
                
                # Generate all audio in batch (or defer if requested)
                if defer_tts:
                    # Return TTS requests for later batch processing
                    return {
                        "scenario": scenario,
                        "conversation": conversation,
                        "personas": {
                            "speaker1": speaker1_persona,
                            "speaker2": speaker2_personas
                        },
                        "tone_data": tone_data,
                        "unique_output_path": str(unique_output_path),
                        "audio_output_path": str(audio_output_path),
                        "tts_requests": {
                            "texts": batch_texts,
                            "output_paths": batch_output_paths,
                            "speakers": batch_speakers,
                            "languages": batch_languages,
                            "instructs": batch_instructs,
                            "metadata": batch_metadata,
                            "speaker1_voice": speaker1_voice,
                            "speaker2_voice": speaker2_voice,
                            "speaker1_gender": speaker1_gender,
                            "speaker2_gender": speaker2_gender
                        }
                    }
                
                # Generate all audio in batch (or defer if requested)
                if defer_tts:
                    # Return TTS requests for later batch processing
                    return {
                        "scenario": scenario,
                        "conversation": conversation,
                        "personas": {
                            "speaker1": speaker1_persona,
                            "speaker2": speaker2_personas
                        },
                        "tone_data": tone_data,
                        "unique_output_path": str(unique_output_path),
                        "audio_output_path": str(audio_output_path),
                        "tts_requests": {
                            "texts": batch_texts,
                            "output_paths": batch_output_paths,
                            "speakers": batch_speakers,
                            "languages": batch_languages,
                            "instructs": batch_instructs,
                            "metadata": batch_metadata,
                            "speaker1_voice": speaker1_voice,
                            "speaker2_voice": speaker2_voice,
                            "speaker1_gender": speaker1_gender,
                            "speaker2_gender": speaker2_gender
                        }
                    }
                
                # Generate all audio in batch
                print(f"  Generating {len(batch_texts)} audio files in batch...")
                # Debug: Print speaker order to verify
                speaker_order = [meta[1] for meta in batch_metadata]
                print(f"  Speaker order: {speaker_order}")
                print(f"  Voice assignments: speaker1={speaker1_voice}, speaker2={speaker2_voice}")
                try:
                    self.tts.batch_synthesize(
                        texts=batch_texts,
                        output_paths=batch_output_paths,
                        speakers=batch_speakers,
                        languages=batch_languages,
                        instructs=batch_instructs
                    )
                    print(f"  ✓ Batch generation completed")
                except Exception as e:
                    print(f"  ✗ Batch generation failed: {e}")
                    all_passed = False
                    self._cleanup_failed_generation(unique_output_path)
                    continue
                
                # Process results and apply post-TTS filter for sentences 4 and 6
                # Use sorted conversation to maintain order
                for sentence_data in sorted_conversation:
                    sentence_num = sentence_data["sentence_number"]
                    text = sentence_data["text"]
                    speaker = sentence_data["speaker"]
                    
                    # For sentences 4 and 6, apply post-TTS filter
                    if sentence_num in self.tone_variation_sentences:
                        # Find the high and low audio paths from metadata
                        high_path = None
                        low_path = None
                        for meta in batch_metadata:
                            if meta[0] == sentence_num and meta[2] == "high":
                                high_path = meta[4]
                            elif meta[0] == sentence_num and meta[2] == "low":
                                low_path = meta[4]
                        
                        if high_path and low_path:
                            # Post-TTS Filter: Check if audio tones are distinguishable
                            print(f"  Applying post-TTS filter for sentence {sentence_num}...")
                            audio_filter_result = self.post_tts_filter.check_audio_distinguishability(
                                high_path, low_path, text
                            )
                            # Track token usage from filter LLM calls
                            if hasattr(self.post_tts_filter, 'llm'):
                                self._track_token_usage(self.post_tts_filter.llm, call_description=f"Post-TTS filter (sentence {sentence_num})")
                            
                            if not audio_filter_result.get("overall_pass", False):
                                print(f"  ✗ Post-TTS filter FAILED for sentence {sentence_num}")
                                print(f"    Reason: {audio_filter_result.get('reason', 'Audio tones not distinguishable')}")
                                all_passed = False
                                # Clean up generated audio files before retrying
                                self._cleanup_failed_generation(unique_output_path)
                                break
                            
                            print(f"  ✓ Post-TTS filter PASSED for sentence {sentence_num}")
                            
                            # Add both audio files with tone descriptions
                            high_tone_desc = tone_data.get(sentence_num, {}).get("high", "")
                            low_tone_desc = tone_data.get(sentence_num, {}).get("low", "")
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
                        # For other sentences, add the single audio file
                        tone_desc = tone_data.get(sentence_num, {}).get("high", "")
                        # Find the audio path from metadata
                        audio_path = None
                        for meta in batch_metadata:
                            if meta[0] == sentence_num:
                                audio_path = meta[4]
                                break
                        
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
                    continue
            else:
                # Original logic for OpenAI TTS (non-batch)
                for sentence_data in conversation:
                    sentence_num = sentence_data["sentence_number"]
                    text = sentence_data["text"]
                    speaker = sentence_data["speaker"]
                    speaker_gender = speaker1_gender if speaker == "speaker1" else speaker2_gender
                    speaker_voice = speaker1_voice if speaker == "speaker1" else speaker2_voice
                    
                    # Get tone description for this sentence
                    tone_info = tone_data.get(sentence_num, {})
                    
                    # For sentences 4 and 6, generate both high and low EQ versions (regardless of speaker)
                    if sentence_num in self.tone_variation_sentences:
                        high_tone_desc = tone_info.get("high", "")
                        low_tone_desc = tone_info.get("low", "")
                        
                        # Generate high EQ audio (use same voice for consistency)
                        print(f"  Generating sentence {sentence_num} - high EQ...")
                        audio_filename_high = f"{audio_counter:02d}.mp3"
                        audio_counter += 1
                        audio_path_high = audio_output_path / audio_filename_high
                        self.generate_speech(text, str(audio_path_high), speaker, speaker_gender, high_tone_desc, speaker_voice)
                        
                        # Generate low EQ audio (use same voice for consistency)
                        print(f"  Generating sentence {sentence_num} - low EQ...")
                        audio_filename_low = f"{audio_counter:02d}.mp3"
                        audio_counter += 1
                        audio_path_low = audio_output_path / audio_filename_low
                        self.generate_speech(text, str(audio_path_low), speaker, speaker_gender, low_tone_desc, speaker_voice)
                        
                        # Post-TTS Filter: Check if audio tones are distinguishable (audio-based only)
                        print(f"  Applying post-TTS filter for sentence {sentence_num}...")
                        audio_filter_result = self.post_tts_filter.check_audio_distinguishability(
                            str(audio_path_high), str(audio_path_low), text
                        )
                        # Track token usage from filter LLM calls
                        if hasattr(self.post_tts_filter, 'llm'):
                            self._track_token_usage(self.post_tts_filter.llm, call_description=f"Post-TTS filter (sentence {sentence_num})")
                        
                        if not audio_filter_result.get("overall_pass", False):
                            print(f"  ✗ Post-TTS filter FAILED for sentence {sentence_num}")
                            print(f"    Reason: {audio_filter_result.get('reason', 'Audio tones not distinguishable')}")
                            all_passed = False
                            # Clean up generated audio files before retrying
                            self._cleanup_failed_generation(unique_output_path)
                            break
                        
                        print(f"  ✓ Post-TTS filter PASSED for sentence {sentence_num}")
                        
                        # Add both audio files with tone descriptions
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
                        # For other sentences, generate one version with tone description
                        print(f"  Generating sentence {sentence_num}...")
                        tone_desc = tone_info.get("high", "")
                        audio_filename = f"{audio_counter:02d}.mp3"
                        audio_counter += 1
                        audio_path = audio_output_path / audio_filename
                        self.generate_speech(text, str(audio_path), speaker, speaker_gender, tone_desc, speaker_voice)
                        
                        audio_files.append({
                            "sentence_number": sentence_num,
                            "speaker": speaker,
                            "text": text,
                            "eq_level": "high",
                            "audio_path": str(audio_path),
                            "tone_description": tone_desc
                        })
            
            if not all_passed:
                print(f"\n✗ Post-TTS filter failed. Retrying...")
                # Cleanup already handled in the loop, but ensure it's done
                if unique_output_path.exists():
                    self._cleanup_failed_generation(unique_output_path)
                continue
            
            # All filters passed! Save metadata (simplified)
            print("\n✓ All filters passed! Saving dataset...")
            
            # Simplify scenario - remove dialogue, add names and voices
            simplified_scenario = {
                "title": scenario.get("title", ""),
                "context": scenario.get("context", ""),
                "description": scenario.get("description", ""),
                "speaker1_name": speaker1_name,
                "speaker1_role": scenario.get("speaker1_role", ""),
                "speaker1_gender": scenario.get("speaker1_gender", "male"),
                "speaker1_persona": speaker1_persona,
                "speaker1_voice": speaker1_voice,
                "speaker2_name": speaker2_name,
                "speaker2_role": scenario.get("speaker2_role", ""),
                "speaker2_gender": scenario.get("speaker2_gender", "female"),
                "speaker2_persona_1": speaker2_persona_1,
                "speaker2_persona_2": speaker2_persona_2,
                "speaker2_persona_3": speaker2_persona_3,
                # Store the final assigned personas (from sentence 4 filtering/assignment)
                "speaker2_persona_high": final_speaker2_persona_high,
                "speaker2_persona_low": final_speaker2_persona_low,
                "speaker2_voice": speaker2_voice,
                "eq_skill_tested": scenario.get("eq_skill_tested", eq_scale)
            }
            
            # Simplify conversation - remove context_note
            simplified_conversation = [
                {
                    "speaker": s["speaker"],
                    "sentence_number": s["sentence_number"],
                    "text": s["text"]
                }
                for s in conversation
            ]
            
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
            
            # Print sample data
            print(f"\n{'='*60}")
            print("DATASET GENERATED SUCCESSFULLY!")
            print(f"{'='*60}")
            print(f"\nOutput Path: {unique_output_path}")
            print(f"Metadata: {metadata_path}")
            print(f"\nSample Data:")
            print(f"  Scenario: {scenario.get('title', 'N/A')}")
            print(f"  EQ Scale: {eq_scale}")
            print(f"  Total Sentences: {len(conversation)}")
            print(f"  Total Audio Files: {len(audio_files)}")
            print(f"\n  Conversation Preview:")
            for sent in conversation[:3]:
                print(f"    Sentence {sent['sentence_number']} ({sent['speaker']}): {sent['text'][:60]}...")
            
            print(f"\n  Audio Files for Sentence 4:")
            sent4_files = [f for f in audio_files if f['sentence_number'] == 4]
            for f in sent4_files:
                print(f"    - {Path(f['audio_path']).name} ({f['eq_level']} EQ)")
            
            print(f"\n  Audio Files for Sentence 6:")
            sent6_files = [f for f in audio_files if f['sentence_number'] == 6]
            for f in sent6_files:
                print(f"    - {Path(f['audio_path']).name} ({f['eq_level']} EQ)")
            
            # Print token usage audit
            print(f"\n{'='*60}")
            print("OPENAI API TOKEN USAGE AUDIT")
            print(f"{'='*60}")
            print(f"Total API Calls: {self._token_usage['api_calls']}")
            print(f"Total Input Tokens (Prompt): {self._token_usage['prompt_tokens']:,}")
            print(f"Total Output Tokens (Completion): {self._token_usage['completion_tokens']:,}")
            print(f"Total Tokens: {self._token_usage['total_tokens']:,}")
            if self._token_usage['api_calls'] > 0:
                avg_prompt = self._token_usage['prompt_tokens'] / self._token_usage['api_calls']
                avg_completion = self._token_usage['completion_tokens'] / self._token_usage['api_calls']
                print(f"Average per Call - Input: {avg_prompt:.0f}, Output: {avg_completion:.0f}")
            
            # List all individual API calls with model names and token usage
            if self._token_usage['calls']:
                print(f"\nIndividual API Calls:")
                for i, call in enumerate(self._token_usage['calls'], 1):
                    print(f"  {i}. {call['description']}")
                    print(f"     Model: {call['model']}")
                    print(f"     Input Tokens: {call['prompt_tokens']:,}")
                    print(f"     Output Tokens: {call['completion_tokens']:,}")
                    print(f"     Total Tokens: {call['total_tokens']:,}")
            
            print(f"{'='*60}\n")
            
            return dataset
        
        # All retries failed - cleanup any remaining files
        if unique_output_path.exists():
            self._cleanup_failed_generation(unique_output_path)
        print(f"\n✗ Failed to generate dataset after {max_retries} attempts")
        return None
    
    def process_deferred_tts(self, deferred_data: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Process deferred TTS requests and apply post-TTS filters.
        
        Args:
            deferred_data: Dictionary returned from generate_complete_dataset with defer_tts=True
                Contains: scenario, conversation, personas, tone_data, unique_output_path,
                audio_output_path, tts_requests
        
        Returns:
            Complete dataset dictionary with audio files, or None if processing failed
        """
        scenario = deferred_data["scenario"]
        conversation = deferred_data["conversation"]
        personas = deferred_data["personas"]
        tone_data = deferred_data["tone_data"]
        unique_output_path = Path(deferred_data["unique_output_path"])
        audio_output_path = Path(deferred_data["audio_output_path"])
        tts_requests = deferred_data["tts_requests"]
        
        batch_texts = tts_requests["texts"]
        batch_output_paths = tts_requests["output_paths"]
        batch_speakers = tts_requests["speakers"]
        batch_languages = tts_requests["languages"]
        batch_instructs = tts_requests["instructs"]
        batch_metadata = tts_requests["metadata"]
        speaker1_voice = tts_requests["speaker1_voice"]
        speaker2_voice = tts_requests["speaker2_voice"]
        speaker1_gender = tts_requests["speaker1_gender"]
        speaker2_gender = tts_requests["speaker2_gender"]
        
        # Process all TTS requests in one batch
        print(f"  Processing {len(batch_texts)} audio files in batch...")
        try:
            self.tts.batch_synthesize(
                texts=batch_texts,
                output_paths=batch_output_paths,
                speakers=batch_speakers,
                languages=batch_languages,
                instructs=batch_instructs
            )
            print(f"  ✓ Batch generation completed")
        except Exception as e:
            print(f"  ✗ Batch generation failed: {e}")
            return None
        
        # Process results and apply post-TTS filter for sentences 4 and 6
        audio_files = []
        all_passed = True
        sorted_conversation = sorted(conversation, key=lambda x: x.get("sentence_number", 0))
        
        for sentence_data in sorted_conversation:
            sentence_num = sentence_data["sentence_number"]
            text = sentence_data["text"]
            speaker = sentence_data["speaker"]
            
            # For sentences 4 and 6, apply post-TTS filter
            if sentence_num in self.tone_variation_sentences:
                # Find the high and low audio paths from metadata
                high_path = None
                low_path = None
                for meta in batch_metadata:
                    if meta[0] == sentence_num and meta[2] == "high":
                        high_path = meta[4]
                    elif meta[0] == sentence_num and meta[2] == "low":
                        low_path = meta[4]
                
                if high_path and low_path:
                    # Post-TTS Filter: Check if audio tones are distinguishable
                    print(f"  Applying post-TTS filter for sentence {sentence_num}...")
                    audio_filter_result = self.post_tts_filter.check_audio_distinguishability(
                        high_path, low_path, text
                    )
                    # Track token usage from filter LLM calls
                    if hasattr(self.post_tts_filter, 'llm'):
                        self._track_token_usage(self.post_tts_filter.llm, call_description=f"Post-TTS filter (sentence {sentence_num})")
                    
                    if not audio_filter_result.get("overall_pass", False):
                        print(f"  ✗ Post-TTS filter FAILED for sentence {sentence_num}")
                        print(f"    Reason: {audio_filter_result.get('reason', 'Audio tones not distinguishable')}")
                        all_passed = False
                        break
                    
                    print(f"  ✓ Post-TTS filter PASSED for sentence {sentence_num}")
                    
                    # Add both audio files with tone descriptions
                    high_tone_desc = tone_data.get(sentence_num, {}).get("high", "")
                    low_tone_desc = tone_data.get(sentence_num, {}).get("low", "")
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
                # For other sentences, add the single audio file
                tone_desc = tone_data.get(sentence_num, {}).get("high", "")
                # Find the audio path from metadata
                audio_path = None
                for meta in batch_metadata:
                    if meta[0] == sentence_num:
                        audio_path = meta[4]
                        break
                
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
            print(f"\n✗ Post-TTS filter failed.")
            return None
        
        # Build final dataset
        speaker1_name = scenario.get("speaker1_name", scenario.get("speaker1_role", "Speaker 1"))
        speaker2_name = scenario.get("speaker2_name", scenario.get("speaker2_role", "Speaker 2"))
        speaker1_persona = personas["speaker1"]
        speaker2_personas = personas["speaker2"]
        speaker2_persona_1 = speaker2_personas[0] if len(speaker2_personas) > 0 else ""
        speaker2_persona_2 = speaker2_personas[1] if len(speaker2_personas) > 1 else ""
        speaker2_persona_3 = speaker2_personas[2] if len(speaker2_personas) > 2 else ""
        final_speaker2_persona_high = tone_data.get(4, {}).get("high_persona", "")
        final_speaker2_persona_low = tone_data.get(4, {}).get("low_persona", "")
        
        from datetime import datetime
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        dataset_id = unique_output_path.name
        
        simplified_scenario = {
            "title": scenario.get("title", ""),
            "context": scenario.get("context", ""),
            "description": scenario.get("description", ""),
            "speaker1_name": speaker1_name,
            "speaker1_role": scenario.get("speaker1_role", ""),
            "speaker1_gender": speaker1_gender,
            "speaker1_persona": speaker1_persona,
            "speaker1_voice": speaker1_voice,
            "speaker2_name": speaker2_name,
            "speaker2_role": scenario.get("speaker2_role", ""),
            "speaker2_gender": speaker2_gender,
            "speaker2_persona_1": speaker2_persona_1,
            "speaker2_persona_2": speaker2_persona_2,
            "speaker2_persona_3": speaker2_persona_3,
            "speaker2_persona_high": final_speaker2_persona_high,
            "speaker2_persona_low": final_speaker2_persona_low,
            "speaker2_voice": speaker2_voice,
            "eq_skill_tested": scenario.get("eq_skill_tested", "")
        }
        
        simplified_conversation = [
            {
                "speaker": s["speaker"],
                "sentence_number": s["sentence_number"],
                "text": s["text"]
            }
            for s in conversation
        ]
        
        dataset = {
            "scenario": simplified_scenario,
            "conversation": simplified_conversation,
            "eq_scale": scenario.get("eq_skill_tested", ""),
            "audio_files": audio_files,
            "generation_metadata": {
                "timestamp": timestamp,
                "dataset_id": dataset_id,
                "output_path": str(unique_output_path),
                "audio_files_count": len(audio_files)
            }
        }
        
        metadata_path = unique_output_path / "metadata.json"
        save_json(dataset, str(metadata_path))
        
        return dataset

