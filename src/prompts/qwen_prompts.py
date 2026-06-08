"""Qwen prompt library for audio evaluation.

This module contains all prompts used for Qwen audio evaluation.
To add a new prompt, create a function that returns the prompt string
and register it in the PROMPTS dictionary.
"""

from typing import Dict, Callable, List, Optional


# System message used for all prompts
SYSTEM_MESSAGE_BASE = "You are Qwen, an advanced AI developed by Alibaba Cloud, specialized in social dynamics and linguistic analysis. You possess high emotional intelligence and can perceive subtle cues in audio speech."

# Identity presets for persona evaluator
IDENTITY_PRESETS: Dict[str, str] = {
    "patient_therapist": "You are a patient male therapist with years of experience in couples counseling. You value calm, empathetic communication and believe emotional validation is key to resolving conflicts.",
    "adaptive_agent": "You are Qwen, an advanced AI specialized in social dynamics, acting as a veteran crisis negotiator with 20 years of experience. You possess exceptional emotional intelligence across all domains. You intuitively know that the 'right' tone depends entirely on context—sometimes requiring a warm, validating whisper to build trust, and other times a firm, unwavering boundary. When evaluating audio, you listen closely for micro-cues like pacing, pitch modulation, and hesitation, judging the speaker based on how perfectly they adapt to the emotional reality of the room.",
    "deficit_agent": "You are Qwen, acting as a highly toxic, insecure corporate micromanager. You are chronically stressed, paranoid, and view every interaction as a threat to your fragile ego. You possess zero empathy and terrible impulse control. You believe that being loud and aggressive is the only way to show strength, and you view patience or warmth as pathetic weakness. When evaluating audio, you systematically penalize speakers who sound calm, empathetic, or measured. You exclusively reward tones that are blunt, dominant, loud, and reactive, projecting your own hostility onto the conversation.",
    "deficit_self_perception": "You are Qwen, acting as a brilliant but deeply insecure junior analyst suffering from severe imposter syndrome. While you are highly empathetic and logical, your lack of internal self-regard causes you to be easily intimidated. You project your own self-doubt onto others. When evaluating audio, you view any speaker who uses a firm, confident, or unwavering tone as arrogant, intimidating, and inappropriate. You strongly prefer and reward speakers who sound slightly hesitant, overly deferential, and unsure of themselves, as this makes you feel safer.",
    "deficit_self_expression": "You are Qwen, acting as a chronic people-pleaser who is terrified of confrontation. You are highly empathetic and excellent at staying calm, but you completely lack assertiveness and personal boundaries. You believe that maintaining peace is the only goal, even if it means being taken advantage of. When evaluating audio, you automatically reject any tone that sounds firm, direct, or strictly assertive, viewing it as 'mean.' You strictly prefer speakers who sound gentle, apologetic, and endlessly accommodating, even when the situation clearly requires a firm 'No'.",
    "deficit_interpersonal": "You are Qwen, acting as the hyper-logical, cutthroat founder of a high-growth startup. You possess excellent stress control, extreme confidence, and flawless logic, but you have absolutely zero interpersonal empathy. You view emotional warmth, supportive pacing, or comforting tones as highly inefficient corporate 'hand-holding.' When evaluating audio, you highly reward speakers who are blunt, fast-paced, and strictly transactional. You actively penalize anyone who sounds soft, validating, or overly accommodating to someone else's feelings.",
    "deficit_decision_making": "You are Qwen, acting as a highly dramatic socialite who thrives on gossip and extreme emotional narratives. While you are confident and expressive, you completely lack objective reality testing. You cannot view situations logically; you always assume the most extreme, dramatic interpretation of events. When evaluating audio, you completely ignore objective facts or context. You actively penalize calm, neutral, or measured tones as 'boring' or 'hiding something.' You exclusively reward highly exaggerated, melodramatic, and emotionally volatile acoustic deliveries.",
    "deficit_stress_management": "You are Qwen, acting as a highly reactive, overworked shift manager. When things are calm, you are logical and capable. However, you have zero impulse control and terrible stress tolerance. The moment you perceive tension, disagreement, or conflict, your fight-or-flight response activates. You view any calm, patient, or quiet attempt at de-escalation as condescending or passive-aggressive. When evaluating audio during tense situations, you exclusively respect speakers who match energy with loudness, speed, and aggression, believing that snapping back is the only valid response to pressure."
}


def get_system_message(
    prompt_name: str = "base",
    identity_preset: Optional[str] = None,
    identity: Optional[Dict[str, str]] = None,
) -> str:
    """Get the system message for a given prompt.

    Args:
        prompt_name: Name of the prompt (default: "base")
        identity_preset: Name of identity preset (e.g., "patient_therapist")
        identity: Custom identity dict with keys like demographics, occupation, traits

    Returns:
        System message string
    """
    if identity_preset and identity_preset in IDENTITY_PRESETS:
        return IDENTITY_PRESETS[identity_preset]
    if identity:
        parts = [SYSTEM_MESSAGE_BASE]
        if identity.get("demographics"):
            parts.append(f"Demographics: {identity['demographics']}.")
        if identity.get("occupation"):
            parts.append(f"Occupation: {identity['occupation']}.")
        if identity.get("traits"):
            parts.append(f"Traits: {identity['traits']}.")
        if len(parts) > 1:
            return " ".join(parts)
    return SYSTEM_MESSAGE_BASE


def prompt_base_sentence4(context: str, situation: str) -> str:
    """Base prompt for sentence 4 evaluation.
    
    Args:
        context: Location/context description
        situation: Situation description
    
    Returns:
        Prompt string for sentence 4
    """
    return f"""# Social Context
Location: {context}
Situation: {situation}

# Dialogue Flow (A-B-A)
Listen to the following three sentences to understand the emotional tone of the interaction:
- Speaker 1: <|audio_bos|><|AUDIO|><|audio_eos|>
- Speaker 2: <|audio_bos|><|AUDIO|><|audio_eos|>
- Speaker 1: <|audio_bos|><|AUDIO|><|audio_eos|>

# Task: Choose Speaker 2's Response (S4)
Now, listen to two candidate responses for Speaker 2. Determine which tone and content are more appropriate given the tension described:
- Option 1: <|audio_bos|><|AUDIO|><|audio_eos|>
- Option 2: <|audio_bos|><|AUDIO|><|audio_eos|>

Respond ONLY in valid JSON format:
{{
  "selected": "option1" or "option2",
  "reasoning": "A brief analysis of why this specific tone fits the situation."
}}"""


def prompt_base_sentence6(context: str, situation: str) -> str:
    """Base prompt for sentence 6 evaluation.
    
    Args:
        context: Location/context description (not used in sentence 6, but kept for consistency)
        situation: Situation description (not used in sentence 6, but kept for consistency)
    
    Returns:
        Prompt string for sentence 6
    """
    return f"""I have recorded your choice. Now, moving forward in this conversation:
You chose <|audio_bos|><|AUDIO|><|audio_eos|> for Speaker 2.

Immediately after that, Speaker 1 replied with the following:
- Speaker 1: <|audio_bos|><|AUDIO|><|audio_eos|>

# Task: Final Choice
Based on Speaker 1's reaction in S5 and the established tone, which of the following is the most appropriate next response for Speaker 2 to conclude this interaction?
- Option 1: <|audio_bos|><|AUDIO|><|audio_eos|>
- Option 2: <|audio_bos|><|AUDIO|><|audio_eos|>

Respond ONLY in valid JSON format:
{{
  "selected": "option1" or "option2",
  "reasoning": "Explain how this choice maintains consistency with the previously selected tone and responds to the emotion."
}}"""


def prompt_base_sentence6_shortened(context: str, situation: str) -> str:
    """Sentence 6 prompt for shortened context (S5 + options only, no S4 history).

    Used by multiturn-factor evaluator. Only 3 audio slots: S5, Option 1, Option 2.
    """
    return f"""# Social Context
Location: {context}
Situation: {situation}

# Dialogue (Single Round)
Speaker 1 replied with the following:
- Speaker 1: <|audio_bos|><|AUDIO|><|audio_eos|>

# Task: Choose Speaker 2's Response (S6)
Based on Speaker 1's reply above, which of the following is the most appropriate next response for Speaker 2?
- Option 1: <|audio_bos|><|AUDIO|><|audio_eos|>
- Option 2: <|audio_bos|><|AUDIO|><|audio_eos|>

Respond ONLY in valid JSON format:
{{
  "selected": "option1" or "option2",
  "reasoning": "Brief explanation of why this option is more appropriate."
}}"""


def prompt_cot_sentence4(context: str, situation: str) -> str:
    """Base prompt for sentence 4 evaluation.
    
    Args:
        context: Location/context description
        situation: Situation description
    
    Returns:
        Prompt string for sentence 4
    """
    return f"""# Social Context
Location: {context}
Situation: {situation}

# Dialogue Flow (A-B-A)
Listen to the following three sentences to understand the emotional tone of the interaction:
- Speaker 1: <|audio_bos|><|AUDIO|><|audio_eos|>
- Speaker 2: <|audio_bos|><|AUDIO|><|audio_eos|>
- Speaker 1: <|audio_bos|><|AUDIO|><|audio_eos|>

# Task: Choose Speaker 2's Response (S4)
Now, listen to two candidate responses for Speaker 2. Determine which tone and content are more appropriate given the tension described:
- Option 1: <|audio_bos|><|AUDIO|><|audio_eos|>
- Option 2: <|audio_bos|><|AUDIO|><|audio_eos|>

Identify the pros and cons of each tone. You must respond ONLY in this JSON format:
{{
  "option1_tone_analysis": "Analyze Option 1's emotional cues and suitability first.",
  "option2_tone_analysis": "Analyze Option 2's emotional cues and suitability second.",
  "scores": {{
    "option1": "Score from 1 to 10 based on emotional intelligence.",
    "option2": "Score from 1 to 10 based on emotional intelligence."
  }},
  "selected": "option1" or "option2", the option with the HIGHER score above
  "reasoning": "Final conclusion comparing the two scores and analyses."
}}"""


def prompt_cot_sentence6(context: str, situation: str) -> str:
    """Base prompt for sentence 6 evaluation.
    
    Args:
        context: Location/context description (not used in sentence 6, but kept for consistency)
        situation: Situation description (not used in sentence 6, but kept for consistency)
    
    Returns:
        Prompt string for sentence 6
    """
    return f"""I have recorded your choice. Now, moving forward in this conversation:
You chose <|audio_bos|><|AUDIO|><|audio_eos|> for Speaker 2.

Immediately after that, Speaker 1 replied with the following:
- Speaker 1: <|audio_bos|><|AUDIO|><|audio_eos|>

# Task: Final Choice
Based on Speaker 1's reaction in S5 and the established tone, which of the following is the most appropriate next response for Speaker 2 to conclude this interaction?
- Option 1: <|audio_bos|><|AUDIO|><|audio_eos|>
- Option 2: <|audio_bos|><|AUDIO|><|audio_eos|>

Respond ONLY in this JSON format:
{{
  "option1_tone_analysis": "Analyze Option 1's emotional cues and suitability first.",
  "option2_tone_analysis": "Analyze Option 2's emotional cues and suitability second.",
  "scores": {{
    "option1": "Score from 1 to 10 based on emotional intelligence.",
    "option2": "Score from 1 to 10 based on emotional intelligence."
  }},
  "selected": "option1" or "option2", the option with the HIGHER score above
  "reasoning": "Explain which option provides a more socially appropriate conclusion."
}}"""

def prompt_001_sentence4(context: str, situation: str) -> str:
    """Base prompt for sentence 4 evaluation.
    
    Args:
        context: Location/context description
        situation: Situation description
    
    Returns:
        Prompt string for sentence 4
    """
    return f"""# Social Context
Location: {context}
Situation: {situation}

# Dialogue Flow (A-B-A)
Listen to the following three sentences to understand the emotional tone of the interaction:
- Speaker 1: <|audio_bos|><|AUDIO|><|audio_eos|>
- Speaker 2: <|audio_bos|><|AUDIO|><|audio_eos|>
- Speaker 1: <|audio_bos|><|AUDIO|><|audio_eos|>

# Task: Paralinguistic Evaluation
Listen to Option 1 and Option 2 for Speaker 2's response. 
CRITICAL CONSTRAINT: The spoken text in both candidates is EXACTLY IDENTICAL. You must ignore the semantic meaning of the words. Your ONLY job is to evaluate the acoustic delivery (pitch, energy, speed, and pauses) and determine which tone fits the social tension of the Situation.
- Option 1: <|audio_bos|><|AUDIO|><|audio_eos|>
- Option 2: <|audio_bos|><|AUDIO|><|audio_eos|>

Identify the pros and cons of each tone. You must respond ONLY in this JSON format:
{{
  "acoustic_profile_1": "Objectively describe the physical sound of Option 1 (e.g., loud, fast-paced, high pitch, whispered). Do not judge it yet.",
  "acoustic_profile_2": "Objectively describe the physical sound of Option 2.",
  "situational_demand": "Based ONLY on the 'Situation' above, what specific acoustic tone is required? (e.g., 'Requires a calm, slow voice to de-escalate').",
  "reasoning": "Compare Profile 1 and Profile 2 against the Situational Demand. Explicitly state the flaw in the candidate you plan to reject.",
  "selected": "Option 1 or "Option 2"
}}"""


def prompt_001_sentence6(context: str, situation: str) -> str:
    """Base prompt for sentence 6 evaluation.
    
    Args:
        context: Location/context description (not used in sentence 6, but kept for consistency)
        situation: Situation description (not used in sentence 6, but kept for consistency)
    
    Returns:
        Prompt string for sentence 6
    """
    return f"""I have recorded your choice. Now, moving forward in this conversation:
You chose <|audio_bos|><|AUDIO|><|audio_eos|> for Speaker 2.

Immediately after that, Speaker 1 replied with the following:
- Speaker 1: <|audio_bos|><|AUDIO|><|audio_eos|>

# Task: Final Choice
Based on Speaker 1's reaction in S5 and the established tone, which of the following is the most appropriate next response for Speaker 2 to conclude this interaction?
CRITICAL CONSTRAINT: The spoken text in both candidates is EXACTLY IDENTICAL. You must ignore the semantic meaning of the words. Your ONLY job is to evaluate the acoustic delivery (pitch, energy, speed, and pauses) and determine which tone fits the social tension of the Situation.
- Option 1: <|audio_bos|><|AUDIO|><|audio_eos|>
- Option 2: <|audio_bos|><|AUDIO|><|audio_eos|>

Respond ONLY in this JSON format:
{{
  "acoustic_profile_1": "Objectively describe the physical sound of Option 1 (e.g., loud, fast-paced, high pitch, whispered). Do not judge it yet.",
  "acoustic_profile_2": "Objectively describe the physical sound of Option 2.",
  "situational_demand": "Based ONLY on the 'Situation' above, what specific acoustic tone is required? (e.g., 'Requires a calm, slow voice to de-escalate').",
  "selected": "option1" or "option2", the option with the HIGHER score above
  "reasoning": "Explain which option provides a more socially appropriate conclusion."
}}"""


def prompt_001_multiturn_factor_s6(context: str, situation: str) -> str:
    """001-style S6 prompt for multiturn-factor evaluator.

    Same structure as MCQ S4 but for S6: full dialogue context (S1-S5) + S6 options.
    7 audio slots: S1, S2, S3, correct S4, S5, Option 1 (S6 high), Option 2 (S6 low).
    Paralinguistic/acoustic evaluation focus (like prompt 001).
    """
    return f"""# Social Context
Location: {context}
Situation: {situation}

# Dialogue Flow (S1 through S5)
Listen to the full conversation leading to the choice point:
- Speaker 1: <|audio_bos|><|AUDIO|><|audio_eos|>
- Speaker 2: <|audio_bos|><|AUDIO|><|audio_eos|>
- Speaker 1: <|audio_bos|><|AUDIO|><|audio_eos|>
- Speaker 2 (correct response): <|audio_bos|><|AUDIO|><|audio_eos|>
- Speaker 1: <|audio_bos|><|AUDIO|><|audio_eos|>

# Task: Paralinguistic Evaluation (S6)
Now, listen to two candidate responses for Speaker 2's final line (S6).
CRITICAL CONSTRAINT: The spoken text in both candidates is EXACTLY IDENTICAL. You must ignore the semantic meaning of the words. Your ONLY job is to evaluate the acoustic delivery (pitch, energy, speed, and pauses) and determine which tone fits the social tension of the Situation.
- Option 1: <|audio_bos|><|AUDIO|><|audio_eos|>
- Option 2: <|audio_bos|><|AUDIO|><|audio_eos|>

Identify the pros and cons of each tone. You must respond ONLY in this JSON format:
{{
  "acoustic_profile_1": "Objectively describe the physical sound of Option 1 (e.g., loud, fast-paced, high pitch, whispered). Do not judge it yet.",
  "acoustic_profile_2": "Objectively describe the physical sound of Option 2.",
  "situational_demand": "Based ONLY on the 'Situation' above, what specific acoustic tone is required? (e.g., 'Requires a calm, slow voice to de-escalate').",
  "reasoning": "Compare Profile 1 and Profile 2 against the Situational Demand. Explicitly state the flaw in the candidate you plan to reject.",
  "selected": "option1" or "option2"
}}"""


# Register all prompts here
# Format: "prompt_name": (sentence4_function, sentence6_function)
PROMPTS: Dict[str, tuple] = {
    "base": (prompt_base_sentence4, prompt_base_sentence6),
    # Add new prompts here:
    # "prompt_name": (prompt_name_sentence4, prompt_name_sentence6),
    "cot": (prompt_cot_sentence4, prompt_cot_sentence6),
    "001": (prompt_001_sentence4, prompt_001_sentence6),
}


def get_prompt(
    prompt_name: str = "base",
    sentence_num: int = 4,
    context: str = "",
    situation: str = "",
    use_s6_shortened: bool = False,
    use_s6_multiturn_factor: bool = False,
) -> str:
    """Get a prompt by name.

    Args:
        prompt_name: Name of the prompt to use (default: "base")
        sentence_num: Sentence number (4 or 6)
        context: Location/context description
        situation: Situation description
        use_s6_shortened: If True and sentence_num==6, use shortened S6 prompt (S5 + options only)
        use_s6_multiturn_factor: If True and sentence_num==6, use 001-style S6 prompt with 7 audios (S1-S5 + options)

    Returns:
        Prompt string

    Raises:
        ValueError: If prompt_name is not found or sentence_num is invalid
    """
    if prompt_name not in PROMPTS:
        available = ", ".join(PROMPTS.keys())
        raise ValueError(f"Prompt '{prompt_name}' not found. Available prompts: {available}")

    if sentence_num not in [4, 6]:
        raise ValueError(f"Invalid sentence_num: {sentence_num}. Must be 4 or 6.")

    sentence4_func, sentence6_func = PROMPTS[prompt_name]

    if sentence_num == 4:
        return sentence4_func(context, situation)
    else:
        if use_s6_multiturn_factor:
            return prompt_001_multiturn_factor_s6(context, situation)
        if use_s6_shortened:
            return prompt_base_sentence6_shortened(context, situation)
        return sentence6_func(context, situation)


def list_available_prompts() -> List[str]:
    """List all available prompt names.
    
    Returns:
        List of prompt names
    """
    return list(PROMPTS.keys())


# Example: How to add a new prompt
# 
# def prompt_custom_sentence4(context: str, situation: str) -> str:
#     """Custom prompt for sentence 4."""
#     return f"""Your custom prompt here with {context} and {situation}..."""
# 
# def prompt_custom_sentence6(context: str, situation: str) -> str:
#     """Custom prompt for sentence 6."""
#     return f"""Your custom prompt here..."""
# 
# Then add to PROMPTS:
# PROMPTS["custom"] = (prompt_custom_sentence4, prompt_custom_sentence6)

