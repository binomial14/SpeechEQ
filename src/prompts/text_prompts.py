"""Prompts for text-only evaluator.

Mirrors the structure of qwen_prompts (audio evaluation) but adapted for text:
- No audio input; instead each line is given as "transcript" (tone description)
- Same Social Context, Dialogue Flow, Task sections
- Same JSON output format

The tone description conveys how the line is delivered (e.g., calm, defensive,
empathetic) so the model can judge emotional appropriateness without hearing audio.
"""

from typing import Dict, List, Optional


def _format_line(text: str, tone: str) -> str:
    """Format a line as 'transcript' (tone description)."""
    if tone:
        return f'"{text}" ({tone})'
    return f'"{text}"'


def _vad_to_tone_description(
    v: float, a: float, d: float,
    vad_percentiles: Optional[Dict[str, tuple]] = None,
) -> str:
    """Convert VAD values to tone description using percentile-based rules.

    Valence: Low (<p25), Neutral (p25-p75), High (>p75)
    Arousal: Low, Neutral, High
    Dominance: Low, Neutral, High
    """
    if vad_percentiles is None:
        p25_v, p75_v = 0.25, 0.75
        p25_a, p75_a = 0.25, 0.75
        p25_d, p75_d = 0.25, 0.75
    else:
        p25_v, p75_v = vad_percentiles.get("v", (0.25, 0.75))
        p25_a, p75_a = vad_percentiles.get("a", (0.25, 0.75))
        p25_d, p75_d = vad_percentiles.get("d", (0.25, 0.75))

    def _valence_desc(val: float) -> str:
        try:
            val = float(val)
            if val < p25_v:
                return "Negative, strained, or distressed tone"
            if val <= p75_v:
                return "Neutral or objective tone"
            return "Positive, warm, or upbeat tone"
        except (ValueError, TypeError):
            return "Unknown valence"

    def _arousal_desc(val: float) -> str:
        try:
            val = float(val)
            if val < p25_a:
                return "Low-energy, quiet, and slow-paced"
            if val <= p75_a:
                return "Moderate conversational energy"
            return "High-energy, loud, and fast-paced"
        except (ValueError, TypeError):
            return "Unknown arousal"

    def _dominance_desc(val: float) -> str:
        try:
            val = float(val)
            if val < p25_d:
                return "Hesitant, unsure, or yielding delivery"
            if val <= p75_d:
                return "Standard, relaxed delivery"
            return "Confident, assertive, and commanding delivery"
        except (ValueError, TypeError):
            return "Unknown dominance"

    parts = [_valence_desc(v), _arousal_desc(a), _dominance_desc(d)]
    return "; ".join(parts)


def _format_line_emotion(
    text: str,
    v: float,
    a: float,
    d: float,
    vad_percentiles: Optional[Dict[str, tuple]] = None,
) -> str:
    """Format a line with VAD-derived tone description (no cat)."""
    tone = _vad_to_tone_description(v, a, d, vad_percentiles)
    return f'"{text}" ({tone})'


def get_prompt_text_sentence4(
    context_lines: str,
    option1_line: str,
    option2_line: str,
    context: str = "",
    situation: str = "",
) -> str:
    """Prompt for sentence 4 evaluation (text + tone only).

    Mirrors prompt_base_sentence4 from qwen_prompts: same sections and structure,
    but dialogue is presented as "transcript" (tone) instead of audio placeholders.
    """
    return f"""# Social Context
Location: {context}
Situation: {situation}

# Dialogue Flow (A-B-A)
Read the following three lines. Each shows the spoken words and, in parentheses, a description of the tone/delivery (e.g., calm, defensive, empathetic):
{context_lines}

# Task: Choose Speaker 2's Response (S4)
Now, read two candidate responses for Speaker 2. The spoken words are IDENTICAL in both options; only the tone differs. Determine which tone is more appropriate given the tension described:
- Option 1: {option1_line}
- Option 2: {option2_line}

Respond ONLY in valid JSON format:
{{
  "selected": "option1" or "option2",
  "reasoning": "A brief analysis of why this specific tone fits the situation."
}}"""


def get_prompt_text_sentence6(
    context_lines: str,
    option1_line: str,
    option2_line: str,
    context: str = "",
    situation: str = "",
) -> str:
    """Prompt for sentence 6 evaluation (text + tone only).

    Mirrors prompt_base_sentence6 from qwen_prompts: records the S4 choice,
    shows S5, then asks for the final choice. Same structure, text+tone instead of audio.
    """
    return f"""# Social Context
Location: {context}
Situation: {situation}

# Dialogue So Far
{context_lines}

# Task: Final Choice
Based on Speaker 1's reaction in S5 and the established tone, which of the following is the most appropriate next response for Speaker 2 to conclude this interaction? The spoken words are IDENTICAL in both options; only the tone differs.
- Option 1: {option1_line}
- Option 2: {option2_line}

Respond ONLY in valid JSON format:
{{
  "selected": "option1" or "option2",
  "reasoning": "Explain how this choice maintains consistency with the previously selected tone and responds to the emotion."
}}"""


def get_prompt_text_sentence4_001(
    context_lines: str,
    option1_line: str,
    option2_line: str,
    context: str = "",
    situation: str = "",
) -> str:
    """001-style paralinguistic prompt: text + delivery description (SER path).

    Mirrors ``prompt_001_sentence4`` but dialogue and options are written lines
    (transcript + delivery cues) instead of audio placeholders.
    """
    return f"""# Social Context
Location: {context}
Situation: {situation}

# Dialogue Flow (A-B-A)
Read the following three lines. Each shows the spoken words and, in parentheses, a description of the delivery (prosody / emotional tone as inferred from cues, not semantics of the words):
{context_lines}

# Task: Paralinguistic Evaluation (text-delivered cues)
Read Option 1 and Option 2 for Speaker 2's response.
CRITICAL CONSTRAINT: The spoken text in both candidates is EXACTLY IDENTICAL. You must ignore the semantic meaning of the words. Your ONLY job is to evaluate the **described delivery** (energy, pacing, assertiveness, valence as given in the parentheses) and determine which fits the social tension of the Situation.
- Option 1: {option1_line}
- Option 2: {option2_line}

Identify the pros and cons of each delivery. You must respond ONLY in this JSON format:
{{
  "acoustic_profile_1": "Describe the delivery implied for Option 1 (e.g., energy, pacing, warmth) using ONLY the transcript line and its parentheses. Do not judge fit yet.",
  "acoustic_profile_2": "Describe the delivery implied for Option 2.",
  "situational_demand": "Based ONLY on the 'Situation' above, what specific delivery is required?",
  "reasoning": "Compare Profile 1 and Profile 2 against the Situational Demand.",
  "selected": "option1" or "option2"
}}"""


def get_prompt_text_sentence6_001(
    selected_s4_line: str,
    s5_line: str,
    option1_line: str,
    option2_line: str,
    context: str = "",
    situation: str = "",
) -> str:
    """001-style S6 text prompt: chosen S4 delivery as text + S5 + options."""
    return f"""# Social Context
Location: {context}
Situation: {situation}

I have recorded your choice. Now, moving forward in this conversation:
You chose the following delivery for Speaker 2's Sentence 4 response: {selected_s4_line}

Immediately after that, Speaker 1 replied with the following:
{s5_line}

# Task: Final Choice
Based on Speaker 1's reaction in S5 and the established tone, which of the following is the most appropriate next response for Speaker 2 to conclude this interaction?
CRITICAL CONSTRAINT: The spoken text in both candidates is EXACTLY IDENTICAL. Ignore word semantics; judge only the **described delivery** in the parentheses.
- Option 1: {option1_line}
- Option 2: {option2_line}

Respond ONLY in this JSON format:
{{
  "acoustic_profile_1": "Describe the delivery implied for Option 1 using ONLY the line and parentheses.",
  "acoustic_profile_2": "Describe the delivery implied for Option 2.",
  "situational_demand": "Based ONLY on the 'Situation' above, what specific delivery is required?",
  "reasoning": "Compare both profiles to the Situational Demand.",
  "selected": "option1" or "option2"
}}"""
