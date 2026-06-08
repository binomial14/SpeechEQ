# Data Generation Tutorial

This document explains how SpeechEQ data is generated, including all prompts and models used.

## Overview

The data generation process creates conversational scenarios that test emotional intelligence (EQ) through audio. Each example consists of:
- A scenario with two speakers
- A 6-sentence conversation
- Audio files for each sentence (with high/low EQ tone variations for sentences 4 and 6)

## Generation Pipeline

### Step 1: Scenario Generation

**Model**: LLM (OpenAI GPT-4, Anthropic Claude, or Qwen)

**Purpose**: Generate a realistic scenario that tests a specific EQ-i 2.0 subscale.

**Prompt**:
```
Based on the EQ-i 2.0 emotional intelligence framework, generate a realistic scenario that tests the '{eq_scale}' scale.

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

Format your response as JSON with keys: title, context, description, speaker1_name, speaker1_role, speaker1_gender, speaker1_persona, speaker2_name, speaker2_role, speaker2_gender, speaker2_persona_1, speaker2_persona_2, speaker2_persona_3, eq_skill_tested
```

**Output**: JSON with scenario details and three personas for speaker 2 (1 high EQ, 2 low EQ).

---

### Step 2: Conversation Generation

**Model**: LLM (OpenAI GPT-4, Anthropic Claude, or Qwen)

**Purpose**: Generate a natural 6-sentence conversation that fits the scenario.

**Prompt**:
```
Based on the following scenario, generate a natural conversation between two speakers with exactly {num_sentences} sentences total.

Scenario:
Title: {scenario.title}
Context: {scenario.context}
Description: {scenario.description}
Speaker 1: {scenario.speaker1_role}
Speaker 2: {scenario.speaker2_role}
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
```

**Output**: JSON array of 6 conversation sentences with speaker assignments.

---

### Step 3: Tone Description Generation

**Model**: LLM (OpenAI GPT-4, Anthropic Claude, or Qwen)

**Purpose**: Generate tone descriptions for TTS that capture emotional variance.

#### For Sentences 1, 2, 3, 5 (Single Tone)

**Prompt**:
```
Generate a single concise instruction sentence that gpt-4o-mini-tts can follow.

Sentence: "{sentence_data.text}"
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

Return ONLY the one instruction sentence.
```

#### For Sentences 4 and 6 (Three Tones, Then Selection)

**Step 3a: Generate Three Tone Descriptions**

**Prompt**:
```
Generate THREE different tone instruction sentences for this line, each based on a different persona. Each should be distinct and emotion-rich.

Sentence: "{sentence_data.text}"
Context: "{context_text}"
Speaker: {speaker}
Personas:
Persona 1: {persona1}
Persona 2: {persona2}
Persona 3: {persona3}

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
["tone for persona 1", "tone for persona 2", "tone for persona 3"]
```

**Step 3b: Select Best High/Low EQ Pair**

**Model**: LLM (OpenAI GPT-4, Anthropic Claude, or Qwen)

**Purpose**: Select the best high EQ and best low EQ tone from the three generated options.

**Prompt**:
```
You are evaluating three tone instruction sentences and their corresponding personas. 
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
{
  "best_high_eq": 1, 2, or 3 (the number of the best high EQ tone-persona pair)
  "best_low_eq": 1, 2, or 3 (the number of the best low EQ tone-persona pair, must be different from best_high_eq)
  "reasoning": "brief explanation of your selections"
}
```

**Output**: Selected high EQ and low EQ tones with corresponding personas.

---

### Step 4: Speech Generation (TTS)

**Model**: OpenAI TTS (`gpt-4o-mini-tts`)

**Purpose**: Convert text to speech with the specified tone.

**Process**:
- Uses OpenAI's `gpt-4o-mini-tts` model
- Takes the sentence text and tone description as instructions
- Assigns consistent voices per speaker based on gender
- Generates audio files:
  - `01.mp3` - Sentence 1
  - `02.mp3` - Sentence 2
  - `03.mp3` - Sentence 3
  - `04.mp3` - Sentence 4 (high EQ)
  - `05.mp3` - Sentence 4 (low EQ)
  - `06.mp3` - Sentence 5
  - `07.mp3` - Sentence 6 (high EQ)
  - `08.mp3` - Sentence 6 (low EQ)

**Voice Assignment**:
- Male voices: `ash`, `ballad`, `echo`, `fable`, `onyx`, `verse`
- Female voices: `alloy`, `coral`, `nova`, `sage`, `shimmer`
- Voices are assigned consistently per speaker across the conversation

---

### Step 5: Post-TTS Filtering

**Model**: Audio feature analysis (librosa) or optional audio model

**Purpose**: Verify that high and low EQ audio tones are distinguishable.

**Method**: Audio feature extraction and comparison
- Extracts features: pitch, speaking rate, spectral centroid, energy, MFCC, tempo
- Calculates differences between high and low EQ audio
- Requires at least 4 distinguishing features (score ≥ 4/8) to pass

**Criteria**:
- Pitch difference > 5%: +2 points
- Speaking rate difference > 10%: +2 points
- Spectral difference > 5%: +1 point
- Energy difference > 15%: +1 point
- MFCC difference > 2: +1 point
- Duration difference > 10%: +1 point

If the filter fails, the generation is retried (up to 3 attempts).

---

## Models Used

| Step | Model | Provider |
|------|-------|----------|
| Scenario Generation | GPT-4 / Claude / Qwen | OpenAI / Anthropic / Qwen |
| Conversation Generation | GPT-4 / Claude / Qwen | OpenAI / Anthropic / Qwen |
| Tone Description | GPT-4 / Claude / Qwen | OpenAI / Anthropic / Qwen |
| High/Low Selection | GPT-4 / Claude / Qwen | OpenAI / Anthropic / Qwen |
| Speech Synthesis | gpt-4o-mini-tts | OpenAI |
| Audio Filtering | librosa (audio features) | Local |

---

## Output Structure

Each generated example includes:
- `metadata.json`: Scenario, conversation, audio file paths, personas, tone descriptions
- `audio/`: Directory with 8 audio files (01-08.mp3)
- Metadata includes all three initial personas and the final selected high/low personas

---

## Configuration

Models and settings are configured in `config.yaml`:
- LLM provider and model selection
- TTS model and voice settings
- Generation parameters (number of sentences, tone variation sentences)
- EQ-i 2.0 subscales to generate

