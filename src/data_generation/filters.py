"""Filters for data generation pipeline."""
import json
from typing import Dict, List, Any, Optional
from pathlib import Path
import librosa
import numpy as np
from src.models.llm_providers import LLMFactory
from src.models.audio_models import AudioModelFactory


class PreTTSFilter:
    """Filter to check if scenario + tone makes sense before TTS generation."""
    
    def __init__(self, llm_provider: str = "openai", config: Optional[Dict[str, Any]] = None):
        """Initialize the filter with LLM provider."""
        self.llm = LLMFactory.create(llm_provider, config.get("llm", {}).get("providers", {}).get(llm_provider, {}) if config else None)
        self.config = config or {}
    
    def check_scenario_tone_appropriateness(self, scenario: Dict[str, Any], 
                                           conversation: List[Dict[str, Any]],
                                           sentence_num: int,
                                           high_tone: Dict[str, Any],
                                           low_tone: Dict[str, Any],
                                           eq_scale: str) -> Dict[str, Any]:
        """Check if scenario + tone combination makes sense and can test appropriateness."""
        sentence_data = next((s for s in conversation if s["sentence_number"] == sentence_num), None)
        if not sentence_data:
            raise ValueError(f"Sentence {sentence_num} not found in conversation")
        
        # Get context sentences (1-3 for sentence 4, 1-5 for sentence 6)
        context_sentences = [s for s in conversation if s["sentence_number"] < sentence_num]
        
        prompt = f"""Evaluate whether this scenario and tone combination can effectively test emotional intelligence.

Scenario:
Title: {scenario.get('title', 'N/A')}
Context: {scenario.get('context', 'N/A')}
Description: {scenario.get('description', 'N/A')}
EQ Scale: {eq_scale}

Context (sentences before):
{json.dumps(context_sentences, indent=2)}

Target Sentence {sentence_num}: "{sentence_data['text']}"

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
        
        response = self.llm.generate(prompt)
        evaluation = extract_json_from_response(response)
        
        if evaluation is None:
            evaluation = {
                "overall_pass": False,
                "error": "Failed to parse evaluation response",
                "raw_response": response
            }
        
        return evaluation


class PostTTSFilter:
    """Filter to check if generated audio tones are distinguishable."""
    
    def __init__(self, audio_model_provider: Optional[str] = None,
                 llm_provider: str = "openai",
                 config: Optional[Dict[str, Any]] = None):
        """Initialize the filter with audio model and/or LLM provider."""
        self.config = config or {}
        self.llm = LLMFactory.create(llm_provider, config.get("llm", {}).get("providers", {}).get(llm_provider, {}) if config else None)
        
        # Initialize audio model if specified
        self.audio_model = None
        if audio_model_provider:
            try:
                audio_config = config.get("audio_models", {}).get("providers", {}).get(audio_model_provider, {}) if config else {}
                self.audio_model = AudioModelFactory.create(audio_model_provider, audio_config)
            except (ValueError, NotImplementedError) as e:
                print(f"Warning: Could not initialize audio model {audio_model_provider}: {e}")
                print("Falling back to LLM-based audio analysis.")
    
    def check_audio_distinguishability(self, high_audio_path: str, low_audio_path: str,
                                      sentence_text: str) -> Dict[str, Any]:
        """Check if the two generated audio files have distinguishable tones."""
        # Check if files exist
        if not Path(high_audio_path).exists():
            return {
                "overall_pass": False,
                "error": f"High EQ audio file not found: {high_audio_path}"
            }
        
        if not Path(low_audio_path).exists():
            return {
                "overall_pass": False,
                "error": f"Low EQ audio file not found: {low_audio_path}"
            }
        
        # Try audio model first if available
        if self.audio_model:
            try:
                audio_comparison = self.audio_model.compare_tones([high_audio_path, low_audio_path])
                # If audio model provides a clear result, use it
                if isinstance(audio_comparison, dict) and "distinguishable" in audio_comparison:
                    return {
                        "overall_pass": audio_comparison.get("distinguishable", False),
                        "audio_model_analysis": audio_comparison,
                        "method": "audio_model"
                    }
            except NotImplementedError:
                pass  # Fall through to LLM-based analysis
        
        # Audio-based analysis - focus purely on tone differences
        try:
            y_high, sr_high = librosa.load(high_audio_path, sr=22050)
            y_low, sr_low = librosa.load(low_audio_path, sr=22050)
            
            # Extract comprehensive audio features for tone analysis
            def extract_tone_features(y, sr):
                # Fundamental frequency (pitch)
                pitches, magnitudes = librosa.piptrack(y=y, sr=sr, threshold=0.1)
                pitch_values = []
                for t in range(pitches.shape[1]):
                    index = magnitudes[:, t].argmax()
                    pitch = pitches[index, t]
                    if pitch > 0:
                        pitch_values.append(pitch)
                avg_pitch = np.mean(pitch_values) if pitch_values else 0
                
                # Speaking rate (words per second approximation)
                duration = len(y) / sr
                # Estimate speaking rate from zero crossings and energy
                zcr = np.mean(librosa.feature.zero_crossing_rate(y)[0])
                speaking_rate = zcr * 100  # Approximation
                
                # Spectral features
                spectral_centroid = np.mean(librosa.feature.spectral_centroid(y=y, sr=sr)[0])
                spectral_rolloff = np.mean(librosa.feature.spectral_rolloff(y=y, sr=sr)[0])
                mfccs = np.mean(librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13), axis=1)
                
                # Energy and dynamics
                rms = np.sqrt(np.mean(y**2))
                energy_variance = np.var(librosa.feature.rms(y=y)[0])
                
                # Prosody features
                tempo, beats = librosa.beat.beat_track(y=y, sr=sr)
                tempo = float(tempo) if len(y) > sr else 0
                
                return {
                    "pitch_mean": float(avg_pitch),
                    "pitch_std": float(np.std(pitch_values)) if pitch_values else 0,
                    "speaking_rate": float(speaking_rate),
                    "spectral_centroid": float(spectral_centroid),
                    "spectral_rolloff": float(spectral_rolloff),
                    "rms_energy": float(rms),
                    "energy_variance": float(energy_variance),
                    "tempo": float(tempo),
                    "duration": float(duration),
                    "mfcc_mean": float(np.mean(mfccs)),
                    "zcr": float(zcr)
                }
            
            features_high = extract_tone_features(y_high, sr_high)
            features_low = extract_tone_features(y_low, sr_low)
            
            # Calculate differences in key tone indicators
            pitch_diff = abs(features_high["pitch_mean"] - features_low["pitch_mean"])
            pitch_diff_pct = pitch_diff / max(features_high["pitch_mean"], features_low["pitch_mean"], 1) * 100
            
            speaking_rate_diff = abs(features_high["speaking_rate"] - features_low["speaking_rate"])
            speaking_rate_diff_pct = speaking_rate_diff / max(features_high["speaking_rate"], features_low["speaking_rate"], 1) * 100
            
            spectral_diff = abs(features_high["spectral_centroid"] - features_low["spectral_centroid"])
            spectral_diff_pct = spectral_diff / max(features_high["spectral_centroid"], features_low["spectral_centroid"], 1) * 100
            
            energy_diff = abs(features_high["rms_energy"] - features_low["rms_energy"])
            energy_diff_pct = energy_diff / max(features_high["rms_energy"], features_low["rms_energy"], 0.001) * 100
            
            # MFCC difference (captures timbre/voice quality)
            mfcc_diff = abs(features_high["mfcc_mean"] - features_low["mfcc_mean"])
            
            # Duration difference
            duration_diff = abs(features_high["duration"] - features_low["duration"])
            duration_diff_pct = duration_diff / max(features_high["duration"], features_low["duration"], 0.1) * 100
            
            # Scoring: Require significant differences in multiple features
            score = 0
            distinctions = []
            
            # Pitch difference (important for tone)
            if pitch_diff_pct > 5:  # 5% pitch difference
                score += 2
                distinctions.append(f"Pitch difference: {pitch_diff_pct:.1f}%")
            elif pitch_diff_pct > 2:
                score += 1
            
            # Speaking rate difference (pace)
            if speaking_rate_diff_pct > 10:  # 10% speaking rate difference
                score += 2
                distinctions.append(f"Speaking rate difference: {speaking_rate_diff_pct:.1f}%")
            elif speaking_rate_diff_pct > 5:
                score += 1
            
            # Spectral centroid difference (voice quality)
            if spectral_diff_pct > 5:
                score += 1
                distinctions.append(f"Spectral difference: {spectral_diff_pct:.1f}%")
            
            # Energy difference (volume/dynamics)
            if energy_diff_pct > 15:
                score += 1
                distinctions.append(f"Energy difference: {energy_diff_pct:.1f}%")
            
            # MFCC difference (timbre)
            if mfcc_diff > 2:
                score += 1
                distinctions.append(f"Timbre difference: {mfcc_diff:.2f}")
            
            # Duration difference
            if duration_diff_pct > 10:
                score += 1
                distinctions.append(f"Duration difference: {duration_diff_pct:.1f}%")
            
            # Require at least 4 points (multiple distinguishing features)
            overall_pass = score >= 4
            
            return {
                "overall_pass": overall_pass,
                "distinction_score": score,
                "max_score": 8,
                "distinctions": distinctions,
                "audio_features": {
                    "high": features_high,
                    "low": features_low,
                    "differences": {
                        "pitch_diff_pct": pitch_diff_pct,
                        "speaking_rate_diff_pct": speaking_rate_diff_pct,
                        "spectral_diff_pct": spectral_diff_pct,
                        "energy_diff_pct": energy_diff_pct,
                        "mfcc_diff": mfcc_diff,
                        "duration_diff_pct": duration_diff_pct
                    }
                },
                "method": "audio_features",
                "reason": "Audio tones are distinguishable" if overall_pass else f"Insufficient tone differences (score: {score}/8, need 4+)"
            }
            
        except Exception as e:
            return {
                "overall_pass": False,
                "error": f"Error analyzing audio: {str(e)}",
                "reason": str(e)
            }

