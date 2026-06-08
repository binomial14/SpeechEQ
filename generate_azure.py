"""
Standalone SpeechEQ data generation using Azure OpenAI (chat + TTS).

Generates one example: scenario -> conversation -> tone descriptions -> audio.
Uses the same voice lists as generate.py (OpenAITTSProvider: MALE_VOICES / FEMALE_VOICES).
All prompts and helpers are in this file (no imports from other project modules).

Usage:
  export AZURE_OPENAI_API_KEY="your-key"
  python generate_azure.py                          # generate 1 example per subscale (all 15)
  python generate_azure.py --subscale "Self-Perception - Self-Regard"   # single subscale
  python generate_azure.py --subscale "Interpersonal - Empathy" --output-dir ./data
"""

import argparse
import hashlib
import json
import os
import random
import re
import shutil
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import librosa
import numpy as np
import yaml
from openai import AzureOpenAI


# -----------------------------------------------------------------------------
# Voice lists (same as OpenAITTSProvider in generate.py pipeline)
# -----------------------------------------------------------------------------
MALE_VOICES = ["ash", "ballad", "echo", "fable", "onyx", "verse"]
FEMALE_VOICES = ["alloy", "coral", "nova", "sage", "shimmer"]
ALL_VOICES = MALE_VOICES + FEMALE_VOICES


# -----------------------------------------------------------------------------
# Config & helpers (no project imports)
# -----------------------------------------------------------------------------
def load_config(config_path: str = "config.yaml") -> dict:
    """Load configuration from YAML file."""
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def extract_json_from_response(response: Optional[str]) -> Optional[Any]:
    """Extract JSON object or array from LLM response (handles markdown code blocks)."""
    if not response:
        return None
    try:
        text = response.strip()
        if "```json" in text:
            text = text.split("```json")[1].split("```")[0].strip()
        elif "```" in text:
            text = text.split("```")[1].split("```")[0].strip()
        return json.loads(text)
    except (json.JSONDecodeError, AttributeError, TypeError):
        return None


def _looks_like_dialogue(text: Any) -> bool:
    """Return True if text looks like actual dialogue, not a JSON fragment or key."""
    if not isinstance(text, str) or len(text.strip()) < 3:
        return False
    t = text.strip()
    # JSON structure fragments that indicate bad parse
    if t.startswith(("[", "{", '"')) and not t.startswith('"') or t.startswith('"\\"'):
        return False
    if '"speaker"' in t[:40] or '"sentence_number"' in t[:50] or '"context_note"' in t[:50]:
        return False
    if t in ("[", "{", "]", "}"):
        return False
    return True


def _extract_json_array_from_text(raw: str) -> Optional[str]:
    """Find outermost [...] in raw and return that substring (for parsing)."""
    start = raw.find("[")
    if start < 0:
        return None
    depth = 0
    in_string = None
    escape = False
    for i, c in enumerate(raw[start:], start=start):
        if escape:
            escape = False
            continue
        if c == "\\" and in_string is not None:
            escape = True
            continue
        if in_string is not None:
            if c == in_string:
                in_string = None
            continue
        if c in ('"', "'"):
            in_string = c
            continue
        if c == "[":
            depth += 1
        elif c == "]":
            depth -= 1
            if depth == 0:
                return raw[start : i + 1]
    return None


def parse_conversation_response(response: Optional[str], num_sentences: int) -> Optional[List[Dict[str, Any]]]:
    """
    Parse LLM conversation response into a list of {speaker, sentence_number, text, context_note}.
    Validates that 'text' fields look like real dialogue; if not, tries regex extraction of "text": "..." values.
    Returns None if parsing fails so caller can use fallback.
    """
    if not response:
        return None
    raw = response.strip()
    if "```json" in raw:
        raw = raw.split("```json")[1].split("```")[0].strip()
    elif "```" in raw:
        raw = raw.split("```")[1].split("```")[0].strip()

    def normalize(conversation: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        out = []
        for i, sent in enumerate(conversation[:num_sentences], 1):
            sn = sent.get("sentence_number", i)
            sp = sent.get("speaker")
            if sp not in ("speaker1", "speaker2"):
                sp = "speaker1" if sn in (1, 3, 5) else "speaker2"
            text = (sent.get("text") or "").strip()
            out.append({
                "speaker": sp,
                "sentence_number": sn,
                "text": text,
                "context_note": (sent.get("context_note") or "").strip(),
            })
        # Enforce speaker pattern
        for s in out:
            sn = s["sentence_number"]
            s["speaker"] = "speaker1" if sn in (1, 3, 5) else "speaker2"
        return out

    # Try parse as JSON array
    to_parse = raw
    array_str = _extract_json_array_from_text(raw)
    if array_str:
        to_parse = array_str
    # Allow trailing commas
    to_parse = re.sub(r",\s*\]", "]", to_parse)
    to_parse = re.sub(r",\s*}", "}", to_parse)
    try:
        parsed = json.loads(to_parse)
    except (json.JSONDecodeError, TypeError):
        parsed = None
    if isinstance(parsed, list) and len(parsed) >= num_sentences:
        if all(isinstance(x, dict) and _looks_like_dialogue(x.get("text")) for x in parsed[:num_sentences]):
            return normalize(parsed[:num_sentences])
    # Fallback: extract "text": "..." values in order (handle escaped quotes inside)
    pattern = re.compile(r'"text"\s*:\s*"((?:[^"\\]|\\.)*)"', re.DOTALL)
    matches = pattern.findall(raw)
    if len(matches) >= num_sentences:
        def unescape_json_string(s: str) -> str:
            return s.replace("\\n", "\n").replace("\\r", "\r").replace("\\t", "\t").replace('\\"', '"').replace("\\\\", "\\")

        conversation = []
        for i, m in enumerate(matches[:num_sentences], 1):
            text = unescape_json_string(m).strip()
            speaker = "speaker1" if i in (1, 3, 5) else "speaker2"
            conversation.append({
                "speaker": speaker,
                "sentence_number": i,
                "text": text,
                "context_note": "",
            })
        if all(_looks_like_dialogue(c["text"]) for c in conversation):
            return conversation
    return None


def save_json(data: Dict[str, Any], file_path: str, indent: int = 2) -> None:
    """Save data to JSON file."""
    Path(file_path).parent.mkdir(parents=True, exist_ok=True)
    with open(file_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=indent, ensure_ascii=False)
        f.flush()
        os.fsync(f.fileno())


def slugify_eq_scale(eq_scale: str) -> str:
    """Convert EQ scale name to a filesystem-safe slug."""
    slug = re.sub(r"[^a-z0-9]+", "_", eq_scale.lower())
    return slug.strip("_") or "eq_scale"


def generate_example_hash(scenario: Dict[str, Any], conversation: List[Dict[str, Any]]) -> str:
    """Hash scenario + conversation for duplicate detection."""
    scenario_key = json.dumps({
        "title": scenario.get("title", ""),
        "context": scenario.get("context", ""),
        "description": scenario.get("description", ""),
    }, sort_keys=True)
    conversation_key = json.dumps([
        {"sentence_number": s.get("sentence_number"), "speaker": s.get("speaker"), "text": (s.get("text") or "").strip()}
        for s in sorted(conversation, key=lambda x: x.get("sentence_number", 0))
    ], sort_keys=True)
    combined = f"{scenario_key}|||{conversation_key}"
    return hashlib.md5(combined.encode()).hexdigest()


def load_eq_subscales(config: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Load all EQ-i 2.0 subscales from config."""
    eq_scales_config = config.get("eq_scales", [])
    subscales = []
    for scale in eq_scales_config:
        scale_name = scale.get("name", "")
        for subscale in scale.get("subscales", []):
            subscales.append({
                "main_scale": scale_name,
                "subscale": subscale.get("name", ""),
                "description": subscale.get("description", ""),
                "full_name": f"{scale_name} - {subscale.get('name', '')}",
            })
    return subscales


def load_existing_example_hashes(output_root: Path, subscale_slug: str) -> Set[str]:
    """Load hashes of existing examples to avoid duplicates."""
    existing = set()
    subscale_dir = output_root / subscale_slug
    if not subscale_dir.exists():
        return existing
    for dataset_dir in subscale_dir.iterdir():
        if not dataset_dir.is_dir():
            continue
        meta_path = dataset_dir / "metadata.json"
        if not meta_path.exists():
            continue
        try:
            with open(meta_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            scenario = data.get("scenario", {})
            conversation = data.get("conversation", [])
            existing.add(generate_example_hash(scenario, conversation))
        except Exception:
            continue
    return existing


def extract_diversity_context(
    output_root: Path, subscale_slug: str, max_examples: int = 20
) -> Dict[str, Any]:
    """Extract topics, names, titles from existing examples for diversity."""
    context: Dict[str, Any] = {
        "topics": set(),
        "names": set(),
        "scenario_titles": [],
    }
    subscale_dir = output_root / subscale_slug
    if not subscale_dir.exists():
        return context
    dirs = sorted(
        [d for d in subscale_dir.iterdir() if d.is_dir()],
        key=lambda x: x.name,
        reverse=True,
    )[:max_examples]
    for dataset_dir in dirs:
        meta_path = dataset_dir / "metadata.json"
        if not meta_path.exists():
            continue
        try:
            with open(meta_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            scenario = data.get("scenario", {})
            title = (scenario.get("title") or "").lower()
            if title:
                context["scenario_titles"].append(title)
            for key in ("speaker1_name", "speaker2_name"):
                name = (scenario.get(key) or "").strip()
                if name:
                    context["names"].add(name)
        except Exception:
            continue
    return context


# -----------------------------------------------------------------------------
# Azure client and API calls
# -----------------------------------------------------------------------------
def init_azure_client(
    api_key: str,
    azure_endpoint: str,
    api_version: str,
) -> AzureOpenAI:
    """Create Azure OpenAI client (used for both chat and TTS)."""
    return AzureOpenAI(
        api_version=api_version,
        azure_endpoint=azure_endpoint,
        api_key=api_key,
    )


def llm_generate(
    client: AzureOpenAI,
    prompt: str,
    chat_model: str,
    temperature: float = 0.8,
    max_tokens: int = 1000,
    stats: Optional[Dict[str, int]] = None,
) -> str:
    """Single chat completion (Azure). If stats is provided, updates it with call count and token usage."""
    response = client.chat.completions.create(
        model=chat_model,
        messages=[{"role": "user", "content": prompt}],
        temperature=temperature,
        max_tokens=max_tokens,
    )
    if stats is not None:
        stats["chat_calls"] = stats.get("chat_calls", 0) + 1
        if getattr(response, "usage", None) is not None:
            u = response.usage
            stats["chat_input_tokens"] = stats.get("chat_input_tokens", 0) + (getattr(u, "input_tokens", None) or getattr(u, "prompt_tokens", 0) or 0)
            stats["chat_output_tokens"] = stats.get("chat_output_tokens", 0) + (getattr(u, "output_tokens", None) or getattr(u, "completion_tokens", 0) or 0)
    return (response.choices[0].message.content or "").strip()


def tts_synthesize(
    client: AzureOpenAI,
    text: str,
    output_path: str,
    voice: str,
    tts_model: str,
    stats: Optional[Dict[str, int]] = None,
) -> str:
    """Synthesize speech with Azure TTS and save to file."""
    if stats is not None:
        stats["tts_calls"] = stats.get("tts_calls", 0) + 1
    with client.audio.speech.with_streaming_response.create(
        model=tts_model,
        voice=voice,
        input=text,
    ) as response:
        response.stream_to_file(output_path)
    return output_path


def get_voice_for_speaker(
    speaker: str,
    gender: Optional[str],
    voice_usage: Dict[str, int],
) -> str:
    """Pick a voice by gender, favoring least-used (same logic as OpenAITTSProvider.get_voice_for_speaker)."""
    if gender:
        g = gender.lower()
        if g in ("male", "man", "m"):
            pool = MALE_VOICES
        elif g in ("female", "woman", "f", "w"):
            pool = FEMALE_VOICES
        else:
            pool = MALE_VOICES if speaker == "speaker1" else FEMALE_VOICES
    else:
        pool = MALE_VOICES if speaker == "speaker1" else FEMALE_VOICES
    min_use = min(voice_usage.get(v, 0) for v in pool)
    least_used = [v for v in pool if voice_usage.get(v, 0) == min_use]
    voice = random.choice(least_used)
    voice_usage[voice] = voice_usage.get(voice, 0) + 1
    return voice


# -----------------------------------------------------------------------------
# Prompts and generation steps (copied from e2e_generator / generator)
# -----------------------------------------------------------------------------
def build_scenario_prompt(eq_scale: str, scenario_type: str) -> str:
    """Build the scenario generation prompt (same as tmp.py / best data pipeline)."""
    return f"""Based on the EQ-i 2.0 emotional intelligence framework, generate a realistic scenario that tests the '{eq_scale}' scale.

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


def build_conversation_prompt(
    scenario: Dict[str, Any],
    eq_scale: str,
    num_sentences: int,
) -> str:
    """Build the conversation generation prompt (same as tmp.py / best data pipeline)."""
    return f"""Based on the following scenario, generate a natural conversation between two speakers with exactly {num_sentences} sentences total.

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
1. Generate exactly {num_sentences} sentences
2. MUST follow the speaker pattern above (1,3,5 = speaker1; 2,4,6 = speaker2)
3. Make the conversation natural and realistic
4. Ensure sentences 4 and 6 (spoken by speaker2) are moments where emotional response/tone matters
5. The conversation should demonstrate the EQ scale being tested

Format as JSON array of objects, each with:
- speaker: "speaker1" or "speaker2" (MUST match the pattern above)
- sentence_number: 1-{num_sentences}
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


def build_tone_description_prompt(
    sentence_text: str,
    context_text: str,
    eq_level: str,
    speaker: str,
    persona: str,
) -> str:
    """Build single tone instruction prompt (same as tmp.py / best data pipeline)."""
    return f"""Generate a single concise instruction sentence that gpt-4o-mini-tts can follow.

Sentence: "{sentence_text}"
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


def build_three_tones_prompt(
    sentence_text: str,
    context_text: str,
    speaker: str,
    personas: List[str],
) -> str:
    """Build prompt for three tone options (one per persona)."""
    persona_context = "\n".join([f"Persona {i+1}: {p}" for i, p in enumerate(personas)])
    return f"""Generate THREE different tone instruction sentences for this line, each based on a different persona. Each should be distinct and emotion-rich.

Sentence: "{sentence_text}"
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


def build_select_high_low_prompt(
    sentence_text: str,
    context: str,
    tones: List[str],
    personas: List[str],
) -> str:
    """Build prompt to select best high EQ and best low EQ from three options."""
    pairs = "\n".join([f'{i+1}. Persona: "{personas[i]}" → Tone: "{tones[i]}"' for i in range(3)])
    return f"""You are evaluating three tone instruction sentences and their corresponding personas. 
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


# -----------------------------------------------------------------------------
# Generation steps
# -----------------------------------------------------------------------------
def generate_scenario(
    client: AzureOpenAI,
    eq_scale: str,
    config: Dict[str, Any],
    output_root: Optional[Path],
    chat_model: str,
    stats: Optional[Dict[str, int]] = None,
) -> Dict[str, Any]:
    """Step 1: Generate scenario (Azure chat). Uses tmp.py / best-data prompts (no diversity avoidance)."""
    scenario_types = config.get("generation", {}).get("scenario_types", ["workplace"])
    scenario_type = scenario_types[0] if scenario_types else "general"

    prompt = build_scenario_prompt(eq_scale, scenario_type)
    response = llm_generate(client, prompt, chat_model, stats=stats)
    scenario = extract_json_from_response(response)

    if scenario is None or not isinstance(scenario, dict):
        gender_combos = [("male", "female"), ("male", "male"), ("female", "female")]
        s1g, s2g = random.choice(gender_combos)
        scenario = {
            "title": "Generated Scenario",
            "speaker1_gender": s1g,
            "speaker2_gender": s2g,
            "speaker1_persona": "Calm, confident professional who responds thoughtfully and empathetically.",
            "speaker2_persona_1": "Emotionally intelligent counterpart who listens, validates feelings, and responds constructively.",
            "speaker2_persona_2": "Emotionally reactive counterpart who responds defensively, dismissively, or sarcastically.",
            "speaker2_persona_3": "Emotionally reactive counterpart who responds anxiously, irritably, or with frustration.",
        }

    for key, default in [
        ("speaker1_gender", lambda: random.choice(["male", "female"])),
        ("speaker2_gender", lambda: random.choice(["male", "female"])),
        ("speaker1_name", lambda: scenario.get("speaker1_role", "Speaker 1")),
        ("speaker2_name", lambda: scenario.get("speaker2_role", "Speaker 2")),
        ("speaker1_persona", lambda: "Calm, confident professional who responds thoughtfully and empathetically."),
        ("speaker2_persona_1", lambda: "Emotionally intelligent counterpart who listens, validates feelings, and responds constructively."),
        ("speaker2_persona_2", lambda: "Emotionally reactive counterpart who responds defensively, dismissively, or sarcastically."),
        ("speaker2_persona_3", lambda: "Emotionally reactive counterpart who responds anxiously, irritably, or with frustration."),
    ]:
        if key not in scenario or not scenario[key]:
            scenario[key] = default() if callable(default) else default

    return scenario


def generate_conversation(
    client: AzureOpenAI,
    scenario: Dict[str, Any],
    eq_scale: str,
    num_sentences: int,
    chat_model: str,
    stats: Optional[Dict[str, int]] = None,
) -> List[Dict[str, Any]]:
    """Step 2: Generate conversation (Azure chat)."""
    prompt = build_conversation_prompt(scenario, eq_scale, num_sentences)
    response = llm_generate(client, prompt, chat_model, stats=stats)
    conversation = parse_conversation_response(response, num_sentences)

    if conversation is None:
        print("    (Conversation JSON parse failed or invalid; using line-split fallback)")
        conversation = []
        for i, line in enumerate((response or "").split("\n")[:num_sentences], 1):
            speaker = "speaker1" if i in (1, 3, 5) else "speaker2"
            text = line.strip().lstrip("- ").strip()
            if text:
                conversation.append({"speaker": speaker, "sentence_number": i, "text": text, "context_note": ""})

    for sent in conversation:
        sn = sent.get("sentence_number")
        correct = "speaker1" if sn in (1, 3, 5) else "speaker2"
        if sent.get("speaker") != correct:
            sent["speaker"] = correct

    return conversation[:num_sentences]


def generate_tone_description(
    client: AzureOpenAI,
    conversation: List[Dict[str, Any]],
    sentence_num: int,
    eq_level: str,
    speaker: str,
    persona: str,
    chat_model: str,
    stats: Optional[Dict[str, int]] = None,
) -> str:
    """Generate single tone instruction (Azure chat)."""
    sent = next((s for s in conversation if s.get("sentence_number") == sentence_num), None)
    if not sent:
        return "Speak clearly and naturally."
    context_sents = [s for s in conversation if s.get("sentence_number", 0) < sentence_num]
    context_text = " ".join([s["text"] for s in context_sents[-2:]]) if context_sents else ""

    prompt = build_tone_description_prompt(sent["text"], context_text, eq_level, speaker, persona)
    response = llm_generate(client, prompt, chat_model, stats=stats)
    tone = (response or "").strip()
    for q in ('"', "'"):
        if tone.startswith(q) and tone.endswith(q) and len(tone) >= 2:
            tone = tone[1:-1]
    return tone or "Speak clearly and naturally."


def generate_three_tone_descriptions(
    client: AzureOpenAI,
    conversation: List[Dict[str, Any]],
    sentence_num: int,
    speaker: str,
    personas: List[str],
    chat_model: str,
    stats: Optional[Dict[str, int]] = None,
) -> List[str]:
    """Generate three tone options (Azure chat), return cleaned list of 3 strings."""
    sent = next((s for s in conversation if s.get("sentence_number") == sentence_num), None)
    if not sent or len(personas) != 3:
        raise ValueError("sentence_num not found or personas length != 3")
    context_sents = [s for s in conversation if s.get("sentence_number", 0) < sentence_num]
    context_text = " ".join([s["text"] for s in context_sents[-2:]]) if context_sents else ""

    prompt = build_three_tones_prompt(sent["text"], context_text, speaker, personas)
    response = llm_generate(client, prompt, chat_model, stats=stats)
    tones = extract_json_from_response(response)
    if not tones or not isinstance(tones, list) or len(tones) != 3:
        tones = [
            generate_tone_description(client, conversation, sentence_num, "varied", speaker, p, chat_model, stats=stats)
            for p in personas
        ]
    cleaned = []
    for t in tones:
        t = str(t).strip()
        for q in ('"', "'"):
            if t.startswith(q) and t.endswith(q) and len(t) >= 2:
                t = t[1:-1]
        cleaned.append(t or "Speak clearly and naturally.")
    return cleaned


def select_best_high_low_eq(
    client: AzureOpenAI,
    tones: List[str],
    personas: List[str],
    sentence_text: str,
    context: str,
    chat_model: str,
    stats: Optional[Dict[str, int]] = None,
) -> Tuple[str, str, str, str, str, str]:
    """Select best high EQ and best low EQ from three tone-persona pairs. Returns (high_tone, low_tone, high_persona, low_persona, removed_tone, removed_persona)."""
    if len(tones) != 3 or len(personas) != 3:
        return tones[0], tones[1], personas[0], personas[1], tones[2], personas[2]

    prompt = build_select_high_low_prompt(sentence_text, context, tones, personas)
    response = llm_generate(client, prompt, chat_model, stats=stats)
    result = extract_json_from_response(response)
    if not result or "best_high_eq" not in result or "best_low_eq" not in result:
        return tones[0], tones[1], personas[0], personas[1], tones[2], personas[2]
    hi, lo = result["best_high_eq"] - 1, result["best_low_eq"] - 1
    if hi < 0 or hi >= 3 or lo < 0 or lo >= 3 or hi == lo:
        return tones[0], tones[1], personas[0], personas[1], tones[2], personas[2]
    rem = next(i for i in range(3) if i != hi and i != lo)
    return (
        tones[hi], tones[lo], personas[hi], personas[lo],
        tones[rem], personas[rem],
    )


def cleanup_failed_generation(output_path: Path) -> None:
    """Remove directory or file on failed generation."""
    try:
        if output_path.exists():
            if output_path.is_dir():
                shutil.rmtree(output_path)
            else:
                output_path.unlink()
    except Exception:
        pass


def _normalize_persona(value: Any) -> str:
    """Ensure persona is a single string (canonical format). If LLM returns dict, use description or flatten."""
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, dict):
        desc = value.get("description") or value.get("persona_description")
        if isinstance(desc, str) and desc.strip():
            return desc.strip()
        resp = value.get("response")
        if isinstance(resp, list) and resp:
            return " ".join(str(x).strip() for x in resp[:3] if x)
        return json.dumps(value)[:500]
    return str(value)[:500]


def _build_pre_tts_prompt(
    scenario: Dict[str, Any],
    conversation: List[Dict[str, Any]],
    sentence_num: int,
    high_tone: Dict[str, Any],
    low_tone: Dict[str, Any],
    eq_scale: str,
) -> str:
    """Build prompt for pre-TTS scenario/tone appropriateness (same as PreTTSFilter)."""
    sentence_data = next((s for s in conversation if s.get("sentence_number") == sentence_num), None)
    if not sentence_data:
        raise ValueError(f"Sentence {sentence_num} not found")
    context_sentences = [s for s in conversation if s.get("sentence_number", 0) < sentence_num]
    return f"""Evaluate whether this scenario and tone combination can effectively test emotional intelligence.

Scenario:
Title: {scenario.get('title', 'N/A')}
Context: {scenario.get('context', 'N/A')}
Description: {scenario.get('description', 'N/A')}
EQ Scale: {eq_scale}

Context (sentences before):
{json.dumps(context_sentences, indent=2)}

Target Sentence {sentence_num}: "{sentence_data.get('text', '')}"

High EQ Tone Description:
Persona: {high_tone.get('persona_description', 'N/A')}
Tone: {high_tone.get('tone_description', 'N/A')}
Vocal Characteristics: {high_tone.get('vocal_characteristics', 'N/A')}
EQ Indicators: {high_tone.get('eq_indicators', 'N/A')}

Low EQ Tone Description:
Persona: {low_tone.get('persona_description', 'N/A')}
Tone: {low_tone.get('tone_description', 'N/A')}
Vocal Characteristics: {low_tone.get('vocal_characteristics', 'N/A')}
EQ Indicators: {low_tone.get('eq_indicators', 'N/A')}

Evaluation Criteria:
1. Scenario-tone alignment: Does the scenario context make sense with both tone options?
2. Testability: Can a listener distinguish which tone is more appropriate given the scenario?
3. Clear distinction: Are the high and low EQ tones clearly different and meaningful?
4. Appropriateness test: Is it clear that one tone (high EQ) is more appropriate than the other (low EQ)?

For each criterion, provide:
- Score: 1-5 (5 = excellent, 1 = poor)
- Reasoning: Brief explanation
- Pass/Fail: Does it meet the requirement?

Format as JSON with keys:
- alignment_score: 1-5
- alignment_reasoning: string
- alignment_pass: boolean
- testability_score: 1-5
- testability_reasoning: string
- testability_pass: boolean
- distinction_score: 1-5
- distinction_reasoning: string
- distinction_pass: boolean
- appropriateness_score: 1-5
- appropriateness_reasoning: string
- appropriateness_pass: boolean
- overall_pass: boolean
- recommendation: string (if fails, what should be changed)"""


def check_scenario_tone_appropriateness(
    client: AzureOpenAI,
    scenario: Dict[str, Any],
    conversation: List[Dict[str, Any]],
    sentence_num: int,
    tone_data_entry: Dict[str, Any],
    eq_scale: str,
    chat_model: str,
    stats: Optional[Dict[str, int]] = None,
) -> Dict[str, Any]:
    """Pre-TTS filter: check if scenario + tone combination can effectively test EQ (same logic as PreTTSFilter)."""
    high_tone = {
        "persona_description": tone_data_entry.get("high_persona", "N/A"),
        "tone_description": tone_data_entry.get("high", "N/A"),
        "vocal_characteristics": "N/A",
        "eq_indicators": "N/A",
    }
    low_tone = {
        "persona_description": tone_data_entry.get("low_persona", "N/A"),
        "tone_description": tone_data_entry.get("low", "N/A"),
        "vocal_characteristics": "N/A",
        "eq_indicators": "N/A",
    }
    prompt = _build_pre_tts_prompt(scenario, conversation, sentence_num, high_tone, low_tone, eq_scale)
    response = llm_generate(client, prompt, chat_model, stats=stats)
    evaluation = extract_json_from_response(response)
    if evaluation is None:
        return {"overall_pass": False, "error": "Failed to parse evaluation response", "raw_response": response}
    return evaluation


def check_audio_distinguishability(high_audio_path: str, low_audio_path: str, sentence_text: str) -> Dict[str, Any]:
    """Post-TTS filter: check if high vs low EQ audio are distinguishable (librosa-based, same as PostTTSFilter)."""
    if not Path(high_audio_path).exists():
        return {"overall_pass": False, "error": f"High EQ audio file not found: {high_audio_path}"}
    if not Path(low_audio_path).exists():
        return {"overall_pass": False, "error": f"Low EQ audio file not found: {low_audio_path}"}
    try:
        y_high, sr_high = librosa.load(high_audio_path, sr=22050)
        y_low, sr_low = librosa.load(low_audio_path, sr=22050)

        def extract_tone_features(y: np.ndarray, sr: int) -> Dict[str, float]:
            pitches, magnitudes = librosa.piptrack(y=y, sr=sr, threshold=0.1)
            pitch_values = []
            for t in range(pitches.shape[1]):
                index = magnitudes[:, t].argmax()
                pitch = pitches[index, t]
                if pitch > 0:
                    pitch_values.append(float(pitch))
            avg_pitch = float(np.mean(pitch_values)) if pitch_values else 0.0
            duration = len(y) / sr
            zcr = float(np.mean(librosa.feature.zero_crossing_rate(y)[0]))
            speaking_rate = zcr * 100
            spectral_centroid = float(np.mean(librosa.feature.spectral_centroid(y=y, sr=sr)[0]))
            spectral_rolloff = float(np.mean(librosa.feature.spectral_rolloff(y=y, sr=sr)[0]))
            mfccs = np.mean(librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13), axis=1)
            rms = float(np.sqrt(np.mean(y ** 2)))
            tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
            # Extract scalar: beat_track can return array (NumPy 1.25+)
            tempo_val = np.asarray(tempo).flat[0] if np.asarray(tempo).size else 0.0
            tempo = float(tempo_val) if len(y) > sr else 0.0
            return {
                "pitch_mean": avg_pitch,
                "pitch_std": float(np.std(pitch_values)) if pitch_values else 0.0,
                "speaking_rate": speaking_rate,
                "spectral_centroid": spectral_centroid,
                "spectral_rolloff": spectral_rolloff,
                "rms_energy": rms,
                "duration": duration,
                "mfcc_mean": float(np.mean(mfccs)),
                "zcr": zcr,
                "tempo": tempo,
            }

        f_high = extract_tone_features(y_high, sr_high)
        f_low = extract_tone_features(y_low, sr_low)
        pitch_diff = abs(f_high["pitch_mean"] - f_low["pitch_mean"])
        pitch_diff_pct = pitch_diff / max(f_high["pitch_mean"], f_low["pitch_mean"], 1) * 100
        sr_diff = abs(f_high["speaking_rate"] - f_low["speaking_rate"])
        sr_diff_pct = sr_diff / max(f_high["speaking_rate"], f_low["speaking_rate"], 1) * 100
        spec_diff = abs(f_high["spectral_centroid"] - f_low["spectral_centroid"])
        spec_diff_pct = spec_diff / max(f_high["spectral_centroid"], f_low["spectral_centroid"], 1) * 100
        energy_diff = abs(f_high["rms_energy"] - f_low["rms_energy"])
        energy_diff_pct = energy_diff / max(f_high["rms_energy"], f_low["rms_energy"], 0.001) * 100
        mfcc_diff = abs(f_high["mfcc_mean"] - f_low["mfcc_mean"])
        duration_diff = abs(f_high["duration"] - f_low["duration"])
        duration_diff_pct = duration_diff / max(f_high["duration"], f_low["duration"], 0.1) * 100

        score = 0
        distinctions: List[str] = []
        if pitch_diff_pct > 5:
            score += 2
            distinctions.append(f"Pitch difference: {pitch_diff_pct:.1f}%")
        elif pitch_diff_pct > 2:
            score += 1
        if sr_diff_pct > 10:
            score += 2
            distinctions.append(f"Speaking rate difference: {sr_diff_pct:.1f}%")
        elif sr_diff_pct > 5:
            score += 1
        if spec_diff_pct > 5:
            score += 1
            distinctions.append(f"Spectral difference: {spec_diff_pct:.1f}%")
        if energy_diff_pct > 15:
            score += 1
            distinctions.append(f"Energy difference: {energy_diff_pct:.1f}%")
        if mfcc_diff > 2:
            score += 1
            distinctions.append(f"Timbre difference: {mfcc_diff:.2f}")
        if duration_diff_pct > 10:
            score += 1
            distinctions.append(f"Duration difference: {duration_diff_pct:.1f}%")
        overall_pass = score >= 4
        return {
            "overall_pass": overall_pass,
            "distinction_score": score,
            "max_score": 8,
            "distinctions": distinctions,
            "reason": "Audio tones are distinguishable" if overall_pass else f"Insufficient tone differences (score: {score}/8, need 4+)",
        }
    except Exception as e:
        return {"overall_pass": False, "error": str(e), "reason": str(e)}


def generate_complete_dataset(
    client: AzureOpenAI,
    eq_scale: str,
    output_dir: str,
    config: Dict[str, Any],
    chat_model: str,
    tts_model: str,
    max_retries: int = 3,
    existing_hashes: Optional[Set[str]] = None,
    generated_hashes: Optional[Set[str]] = None,
) -> Optional[Dict[str, Any]]:
    """
    Generate one full SpeechEQ example: scenario -> conversation -> tones -> audio (Azure TTS).
    Includes pre-TTS filter (scenario/tone appropriateness) and post-TTS filter (audio distinguishability).
    """
    output_root = Path(output_dir)
    output_root.mkdir(parents=True, exist_ok=True)
    gen_config = config.get("generation", {})
    num_sentences = gen_config.get("num_sentences", 6)
    tone_variation_sentences = gen_config.get("tone_variation_sentences", [4, 6])
    subscale_slug = slugify_eq_scale(eq_scale)
    existing_hashes = existing_hashes or set()
    generated_hashes = generated_hashes or set()

    for attempt in range(max_retries):
        print(f"\n--- Attempt {attempt + 1}/{max_retries} ---")
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        dataset_id = f"{timestamp}_{uuid.uuid4().hex[:12]}"
        unique_output_path = output_root / subscale_slug / dataset_id
        unique_output_path.mkdir(parents=True, exist_ok=True)
        (unique_output_path / "audio").mkdir(parents=True, exist_ok=True)
        audio_output_path = unique_output_path / "audio"
        print(f"  Output path: {unique_output_path}")

        try:
            stats: Dict[str, int] = {"chat_calls": 0, "chat_input_tokens": 0, "chat_output_tokens": 0, "tts_calls": 0}
            # Step 1: Scenario
            print("  Step 1: Generating scenario...")
            scenario = generate_scenario(client, eq_scale, config, output_root, chat_model, stats=stats)
            print(f"    Scenario: {scenario.get('title', 'N/A')}")
            # Normalize persona fields to plain strings (canonical format)
            for key in ("speaker1_persona", "speaker2_persona_1", "speaker2_persona_2", "speaker2_persona_3"):
                if key in scenario and scenario[key] is not None:
                    scenario[key] = _normalize_persona(scenario[key])
            # Step 2: Conversation
            print("  Step 2: Generating conversation...")
            conversation = generate_conversation(client, scenario, eq_scale, num_sentences, chat_model, stats=stats)
            if len(conversation) < num_sentences:
                print(f"    Failed: only {len(conversation)} sentences (need {num_sentences})")
                cleanup_failed_generation(unique_output_path)
                continue
            print(f"    Generated {len(conversation)} sentences")
            for s in conversation:
                print(f"      {s['sentence_number']} ({s['speaker']}): {s['text'][:60]}{'...' if len(s['text']) > 60 else ''}")

            example_hash = generate_example_hash(scenario, conversation)
            if example_hash in generated_hashes or example_hash in existing_hashes:
                print("    Skipping: duplicate scenario+conversation (hash already seen)")
                cleanup_failed_generation(unique_output_path)
                continue
            generated_hashes.add(example_hash)

            # Step 3: Tone descriptions
            print("  Step 3: Generating tone descriptions...")
            speaker1_persona = scenario.get("speaker1_persona", "") or "Calm, confident professional who responds thoughtfully and empathetically."
            speaker2_persona_1 = scenario.get("speaker2_persona_1", "") or "Emotionally intelligent counterpart who listens, validates feelings, and responds constructively."
            speaker2_persona_2 = scenario.get("speaker2_persona_2", "") or "Emotionally reactive counterpart who responds defensively, dismissively, or sarcastically."
            speaker2_persona_3 = scenario.get("speaker2_persona_3", "") or "Emotionally reactive counterpart who responds anxiously, irritably, or with frustration."
            speaker2_personas = [speaker2_persona_1, speaker2_persona_2, speaker2_persona_3]
            tone_data: Dict[int, Dict[str, Any]] = {}
            final_speaker2_persona_high = speaker2_persona_1
            final_speaker2_persona_low = speaker2_persona_2

            for sent in conversation:
                sentence_num = sent["sentence_number"]
                speaker = sent["speaker"]
                if sentence_num in tone_variation_sentences:
                    print(f"    Sentence {sentence_num}: generating 3 tones, then selecting best high/low EQ...")
                    personas_for_tone = [speaker1_persona] * 3 if speaker == "speaker1" else speaker2_personas
                    three_tones = generate_three_tone_descriptions(
                        client, conversation, sentence_num, speaker, personas_for_tone, chat_model, stats=stats
                    )
                    context_sents = [s for s in conversation if s.get("sentence_number", 0) < sentence_num]
                    context_text = " ".join([s["text"] for s in context_sents[-2:]]) if context_sents else ""
                    high_tone, low_tone, high_persona, low_persona, _, _ = select_best_high_low_eq(
                        client, three_tones, personas_for_tone, sent["text"], context_text, chat_model, stats=stats
                    )
                    print(f"      High: {high_tone[:50]}...")
                    print(f"      Low:  {low_tone[:50]}...")
                    tone_data[sentence_num] = {"high": high_tone, "low": low_tone, "high_persona": high_persona, "low_persona": low_persona}
                    if sentence_num == 4:
                        final_speaker2_persona_high = high_persona
                        final_speaker2_persona_low = low_persona
                else:
                    print(f"    Sentence {sentence_num}: single tone (high EQ)...")
                    persona_text = speaker1_persona if speaker == "speaker1" else speaker2_personas[0]
                    tone_desc = generate_tone_description(
                        client, conversation, sentence_num, "high", speaker, persona_text, chat_model, stats=stats
                    )
                    tone_data[sentence_num] = {"high": tone_desc}

            # Pre-TTS filter: check scenario/tone appropriateness for sentences 4 and 6
            print("  Pre-TTS filter: checking scenario/tone appropriateness for sentences 4 and 6...")
            pre_tts_passed = True
            for sentence_num in tone_variation_sentences:
                if sentence_num not in tone_data:
                    continue
                pre_result = check_scenario_tone_appropriateness(
                    client, scenario, conversation, sentence_num, tone_data[sentence_num], eq_scale, chat_model, stats=stats
                )
                if not pre_result.get("overall_pass", False):
                    print(f"    Sentence {sentence_num}: FAILED - {pre_result.get('reason', pre_result.get('error', 'unknown'))}")
                    cleanup_failed_generation(unique_output_path)
                    pre_tts_passed = False
                    break
                print(f"    Sentence {sentence_num}: passed")
            if not pre_tts_passed:
                continue

            # Step 4: Audio (Azure TTS)
            print("  Step 4: Generating audio (Azure TTS)...")
            speaker1_gender = scenario.get("speaker1_gender", "male")
            speaker2_gender = scenario.get("speaker2_gender", "female")
            voice_usage: Dict[str, int] = {v: 0 for v in ALL_VOICES}
            speaker1_voice = get_voice_for_speaker("speaker1", speaker1_gender, voice_usage)
            speaker2_voice = get_voice_for_speaker("speaker2", speaker2_gender, voice_usage)
            print(f"    Voices: speaker1={speaker1_voice}, speaker2={speaker2_voice}")

            # Explicit file index: sentence 1→01, 2→02, 3→03, 4→04+05, 5→06, 6→07+08
            audio_files: List[Dict[str, Any]] = []
            next_file_index = 1
            sorted_conv = sorted(conversation, key=lambda x: x.get("sentence_number", 0))
            max_tts_retries = 3
            tts_filter_ok = True

            for sent in sorted_conv:
                sentence_num = sent["sentence_number"]
                text = sent["text"]
                speaker = sent["speaker"]
                voice = speaker1_voice if speaker == "speaker1" else speaker2_voice
                tone_info = tone_data.get(sentence_num, {})

                if sentence_num in tone_variation_sentences:
                    high_tone_desc = tone_info.get("high", "")
                    low_tone_desc = tone_info.get("low", "")
                    idx_high = next_file_index
                    idx_low = next_file_index + 1
                    fname_high = f"{idx_high:02d}.mp3"
                    fname_low = f"{idx_low:02d}.mp3"
                    out_high = str((audio_output_path / fname_high).resolve())
                    out_low = str((audio_output_path / fname_low).resolve())
                    passed = False
                    for tts_attempt in range(max_tts_retries):
                        print(f"    Writing {fname_high}, {fname_low} (sentence {sentence_num}, high/low EQ)...")
                        tts_synthesize(client, text, out_high, voice, tts_model, stats=stats)
                        tts_synthesize(client, text, out_low, voice, tts_model, stats=stats)
                        filter_result = check_audio_distinguishability(out_high, out_low, text)
                        if filter_result.get("overall_pass", False):
                            print(f"    TTS filter sentence {sentence_num}: passed (score {filter_result.get('distinction_score', '?')}/{filter_result.get('max_score', 8)})")
                            audio_files.append({
                                "sentence_number": sentence_num,
                                "speaker": speaker,
                                "text": text,
                                "eq_level": "high",
                                "audio_path": out_high,
                                "tone_description": high_tone_desc,
                            })
                            audio_files.append({
                                "sentence_number": sentence_num,
                                "speaker": speaker,
                                "text": text,
                                "eq_level": "low",
                                "audio_path": out_low,
                                "tone_description": low_tone_desc,
                            })
                            passed = True
                            break
                        print(f"    TTS filter sentence {sentence_num}: failed (attempt {tts_attempt + 1}/{max_tts_retries}) - {filter_result.get('reason', filter_result.get('error', 'unknown'))}")
                    if not passed:
                        print(f"    TTS filter sentence {sentence_num}: failed after {max_tts_retries} retries")
                        cleanup_failed_generation(unique_output_path)
                        tts_filter_ok = False
                        break
                    next_file_index += 2
                else:
                    tone_desc = tone_info.get("high", "")
                    idx = next_file_index
                    fname = f"{idx:02d}.mp3"
                    out_path = str((audio_output_path / fname).resolve())
                    print(f"    Writing {fname} (sentence {sentence_num})...")
                    tts_synthesize(client, text, out_path, voice, tts_model, stats=stats)
                    audio_files.append({
                        "sentence_number": sentence_num,
                        "speaker": speaker,
                        "text": text,
                        "eq_level": "high",
                        "audio_path": out_path,
                        "tone_description": tone_desc,
                    })
                    next_file_index += 1

            if not tts_filter_ok:
                continue

            # Build and save metadata
            simplified_scenario = {
                "title": scenario.get("title", ""),
                "context": scenario.get("context", ""),
                "description": scenario.get("description", ""),
                "speaker1_name": scenario.get("speaker1_name", "Speaker 1"),
                "speaker1_role": scenario.get("speaker1_role", ""),
                "speaker1_gender": speaker1_gender,
                "speaker1_persona": speaker1_persona,
                "speaker1_voice": speaker1_voice,
                "speaker2_name": scenario.get("speaker2_name", "Speaker 2"),
                "speaker2_role": scenario.get("speaker2_role", ""),
                "speaker2_gender": speaker2_gender,
                "speaker2_persona_1": speaker2_persona_1,
                "speaker2_persona_2": speaker2_persona_2,
                "speaker2_persona_3": speaker2_persona_3,
                "speaker2_persona_high": final_speaker2_persona_high,
                "speaker2_persona_low": final_speaker2_persona_low,
                "speaker2_voice": speaker2_voice,
                "eq_skill_tested": scenario.get("eq_skill_tested", eq_scale),
            }
            simplified_conversation = [
                {"speaker": s["speaker"], "sentence_number": s["sentence_number"], "text": s["text"]}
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
                    "audio_files_count": len(audio_files),
                },
            }
            save_json(dataset, str(unique_output_path / "metadata.json"))
            total_tokens = stats.get("chat_input_tokens", 0) + stats.get("chat_output_tokens", 0)
            print("  --- API usage summary ---")
            print(f"  Chat API calls: {stats.get('chat_calls', 0)}")
            print(f"  Chat input tokens:  {stats.get('chat_input_tokens', 0)}")
            print(f"  Chat output tokens: {stats.get('chat_output_tokens', 0)}")
            print(f"  Chat total tokens:  {total_tokens}")
            print(f"  TTS API calls: {stats.get('tts_calls', 0)}")
            print("  All steps completed. Metadata saved.")
            return dataset

        except Exception as e:
            print(f"  Attempt {attempt + 1} failed: {e}")
            cleanup_failed_generation(unique_output_path)

    print(f"Generation failed after {max_retries} attempts.")
    return None


# -----------------------------------------------------------------------------
# CLI: generate one example per subscale, or one for a given subscale
# -----------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate SpeechEQ examples using Azure OpenAI (chat + TTS). Without --subscale, generates 1 example per subscale (15 total)."
    )
    parser.add_argument("--subscale", type=str, default=None, help="EQ subscale (e.g. 'Self-Perception - Self-Regard'). If omitted, generate 1 example per subscale.")
    parser.add_argument("--output-dir", type=str, default="./data")
    parser.add_argument("--config", type=str, default="config.yaml", help="Path to config file related to EQ subscales and their descriptions")
    parser.add_argument("--azure-endpoint", type=str, default="https://lyuan-mm2mg1jg-eastus2.cognitiveservices.azure.com/")
    parser.add_argument("--api-version", type=str, default="2024-12-01-preview")
    parser.add_argument("--chat-model", type=str, default="gpt-4o", help="Azure chat deployment name")
    parser.add_argument("--tts-model", type=str, default="gpt-4o-mini-tts", help="Azure TTS model name")
    args = parser.parse_args()

    api_key = os.getenv("AZURE_OPENAI_API_KEY")
    if not api_key:
        raise SystemExit("Set AZURE_OPENAI_API_KEY.")
    client = init_azure_client(api_key, args.azure_endpoint, args.api_version)
    config = load_config(args.config)
    all_subscales = load_eq_subscales(config)

    if args.subscale:
        # Single subscale: match and generate one example
        match = next((s for s in all_subscales if s["subscale"] == args.subscale or s["full_name"] == args.subscale), None)
        if not match:
            raise SystemExit(f"Subscale '{args.subscale}' not found. Available: {[s['full_name'] for s in all_subscales]}")
        subscales_to_run = [match]
    else:
        # No --subscale: generate 1 example per subscale (all 15)
        subscales_to_run = all_subscales
        print(f"Generating 1 example per subscale ({len(subscales_to_run)} subscales).\n")

    output_root = Path(args.output_dir)
    output_root.mkdir(parents=True, exist_ok=True)
    generated_count = 0
    failed: List[str] = []

    for i, scale_info in enumerate(subscales_to_run, 1):
        eq_scale = scale_info["full_name"]
        if len(subscales_to_run) > 1:
            print(f"\n{'='*60}\n[{i}/{len(subscales_to_run)}] {eq_scale}\n{'='*60}")
        else:
            print(f"Generating one example for: {eq_scale}")
        existing = load_existing_example_hashes(output_root, slugify_eq_scale(eq_scale))
        dataset = generate_complete_dataset(
            client=client,
            eq_scale=eq_scale,
            output_dir=args.output_dir,
            config=config,
            chat_model=args.chat_model,
            tts_model=args.tts_model,
            existing_hashes=existing,
            generated_hashes=set(),
        )
        if dataset:
            generated_count += 1
            if len(subscales_to_run) > 1:
                print(f"\n[{i}/{len(subscales_to_run)}] Done: {dataset['generation_metadata']['output_path']}")
            else:
                print(f"\nDone. Output: {dataset['generation_metadata']['output_path']}")
        else:
            failed.append(eq_scale)
            if len(subscales_to_run) == 1:
                raise SystemExit("Generation failed after retries.")

    if len(subscales_to_run) > 1:
        print(f"\n{'='*60}")
        print(f"Completed: {generated_count}/{len(subscales_to_run)} subscales generated.")
        if failed:
            print(f"Failed: {', '.join(failed)}")
        print(f"{'='*60}\n")
        if failed:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
