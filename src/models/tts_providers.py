"""TTS Provider abstraction layer for flexible text-to-speech usage."""
from abc import ABC, abstractmethod
from typing import Optional, Dict, Any, List
import os
import random
import threading
from pathlib import Path
from openai import OpenAI

try:
    import torch
    import soundfile as sf
    from qwen_tts import Qwen3TTSModel
    QWEN_TTS_AVAILABLE = True
except ImportError:
    QWEN_TTS_AVAILABLE = False
    torch = None
    sf = None
    Qwen3TTSModel = None

try:
    os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
    from vllm import SamplingParams
    from vllm_omni import Omni
    VLLM_OMNI_AVAILABLE = True
except ImportError:
    VLLM_OMNI_AVAILABLE = False
    SamplingParams = None
    Omni = None


class TTSProvider(ABC):
    """Abstract base class for TTS providers."""
    
    @abstractmethod
    def synthesize(self, text: str, output_path: str, **kwargs) -> str:
        """Synthesize speech from text and save to file."""
        pass


class OpenAITTSProvider(TTSProvider):
    """OpenAI TTS API provider using gpt-4o-mini-tts model."""
    
    # All OpenAI TTS voices for gpt-4o-mini-tts (11 total)
    # This is the voices corresponding to the gender of the speaker, checked manually.
    MALE_VOICES = ["ash", "ballad", "echo", "fable", "onyx", "verse"]
    FEMALE_VOICES = ["alloy", "coral", "nova", "sage", "shimmer"]
    ALL_VOICES = MALE_VOICES + FEMALE_VOICES
    
    def __init__(self, model: str = "gpt-4o-mini-tts", voice: str = "alloy", shared_voice_tracker: Optional[Dict[str, Any]] = None):
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("OPENAI_API_KEY not found in environment variables")
        self.client = OpenAI(api_key=api_key)
        self.model = model
        self.default_voice = voice
        # Store voice assignments per speaker to ensure consistency
        self._speaker_voices: Dict[str, str] = {}
        # Use shared voice tracker if provided (for thread-safe tracking across instances)
        self._shared_voice_tracker = shared_voice_tracker
        if shared_voice_tracker:
            self._voice_usage_count = shared_voice_tracker.get("voice_usage_count", {v: 0 for v in self.ALL_VOICES})
            self._voice_lock = shared_voice_tracker.get("lock")
        else:
            self._voice_usage_count = {v: 0 for v in self.ALL_VOICES}
            self._voice_lock = None
    
    def reset_voice_assignments(self):
        """Reset cached voice assignments (call at the start of each dataset).
        Note: Does NOT reset shared voice tracker if using one (to maintain usage across datasets)."""
        self._speaker_voices = {}
        # Only reset local counter if not using shared tracker
        if not self._shared_voice_tracker:
            self._voice_usage_count = {v: 0 for v in self.ALL_VOICES}
    
    def get_voice_for_speaker(self, speaker: str, gender: Optional[str] = None) -> str:
        """Get consistent voice for speaker based on gender. Reuses same voice for same speaker.
        Randomly selects from least-used voices to ensure variety. Thread-safe when using shared tracker."""
        # If we already assigned a voice to this speaker, reuse it
        if speaker in self._speaker_voices:
            return self._speaker_voices[speaker]
        
        # Use lock if shared tracker is being used
        lock_context = self._voice_lock if self._voice_lock else None
        
        def _select_voice():
            # Assign a new voice based on gender
            if gender:
                gender_lower = gender.lower()
                if gender_lower in ["male", "man", "m"]:
                    # Choose from least used male voices (randomize among equally-used voices)
                    available_voices = [v for v in self.MALE_VOICES if v not in self._speaker_voices.values()]
                    if not available_voices:
                        available_voices = self.MALE_VOICES
                    
                    # Find minimum usage count
                    min_usage = min(self._voice_usage_count[v] for v in available_voices)
                    # Get all voices with minimum usage
                    least_used_voices = [v for v in available_voices if self._voice_usage_count[v] == min_usage]
                    # Randomly select from least-used voices
                    voice = random.choice(least_used_voices)
                elif gender_lower in ["female", "woman", "f", "w"]:
                    # Choose from least used female voices (randomize among equally-used voices)
                    available_voices = [v for v in self.FEMALE_VOICES if v not in self._speaker_voices.values()]
                    if not available_voices:
                        available_voices = self.FEMALE_VOICES
                    
                    # Find minimum usage count
                    min_usage = min(self._voice_usage_count[v] for v in available_voices)
                    # Get all voices with minimum usage
                    least_used_voices = [v for v in available_voices if self._voice_usage_count[v] == min_usage]
                    # Randomly select from least-used voices
                    voice = random.choice(least_used_voices)
                else:
                    # Default based on speaker - randomize
                    voices = self.MALE_VOICES if speaker == "speaker1" else self.FEMALE_VOICES
                    voice = random.choice(voices)
            else:
                # Default: speaker1 gets male voice, speaker2 gets female voice - randomize
                voices = self.MALE_VOICES if speaker == "speaker1" else self.FEMALE_VOICES
                voice = random.choice(voices)
            
            # Store the assignment and update usage count
            self._speaker_voices[speaker] = voice
            self._voice_usage_count[voice] += 1
            return voice
        
        # Execute with lock if using shared tracker
        if lock_context:
            with lock_context:
                return _select_voice()
        else:
            return _select_voice()
    
    def synthesize(self, text: str, output_path: str, **kwargs) -> str:
        """Synthesize speech using OpenAI TTS API."""
        model = kwargs.get("model", self.model)
        voice = kwargs.get("voice", kwargs.get("speaker_voice", self.default_voice))
        instructions = kwargs.get("instructions")
        
        # Print inputs before calling OpenAI TTS API
        print("  [OpenAI TTS] Inputs:")
        print(f"    model: {model}")
        print(f"    voice: {voice}")
        print(f"    output_path: {output_path}")
        print(f"    input (text): {text!r}")
        print(f"    instructions: {instructions!r}")
        
        # Ensure output directory exists
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        
        response = self.client.audio.speech.create(
            model=model,
            voice=voice,
            input=text,
            instructions=instructions
        )
        
        response.stream_to_file(output_path)
        return output_path


class Qwen3TTSProvider(TTSProvider):
    """Qwen3-TTS provider using qwen_tts library.
    
    Qwen3-TTS uses speaker names/IDs instead of voice names, and supports
    tone/emotion instructions through prompt text.
    """
    
    # Qwen3-TTS uses speaker names/IDs. We'll map gender to appropriate speaker names.
    # These are example speaker names - adjust based on actual Qwen3-TTS API
    MALE_SPEAKERS = ["Uncle_Fu", "Dylan", "Eric", "Ryan", "Aiden"]
    FEMALE_SPEAKERS = ["Vivian", "Serena", "Ono_Anna", "Sohee"]
    ALL_SPEAKERS = MALE_SPEAKERS + FEMALE_SPEAKERS
    
    def __init__(self, model: Optional[str] = None, device: str = "cuda", 
                 dtype: str = "bfloat16", attn_implementation: str = "flash_attention_2",
                 shared_voice_tracker: Optional[Dict[str, Any]] = None,
                 use_vllm: bool = False, stage_configs_path: Optional[str] = None):
        """Initialize Qwen3-TTS provider.
        
        Args:
            model: Model name (e.g., "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice" or None for default)
            device: Device to use ("cuda:0", "cuda", or "cpu")
            dtype: Data type for model (default: "bfloat16")
            attn_implementation: Attention implementation (default: "flash_attention_2")
            shared_voice_tracker: Shared dict for thread-safe speaker tracking
            use_vllm: If True, use vLLM Omni for inference (faster, requires vllm-omni package)
            stage_configs_path: Optional path to stage configs file for vLLM Omni
        """
        self.model_name = model or "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice"
        self.use_vllm = use_vllm
        self.stage_configs_path = stage_configs_path
        self.default_speaker = "Sohee"
        
        # Store speaker assignments per speaker to ensure consistency
        self._speaker_assignments: Dict[str, str] = {}
        # Use shared voice tracker if provided (for thread-safe tracking across instances)
        self._shared_voice_tracker = shared_voice_tracker
        if shared_voice_tracker:
            self._speaker_usage_count = shared_voice_tracker.get("speaker_usage_count", {s: 0 for s in self.ALL_SPEAKERS})
            self._speaker_lock = shared_voice_tracker.get("lock")
        else:
            self._speaker_usage_count = {s: 0 for s in self.ALL_SPEAKERS}
            self._speaker_lock = None
        
        # Thread lock for model access (for shared model instances in parallel workers)
        self._model_lock = threading.Lock()
        
        if use_vllm:
            # Initialize vLLM Omni
            if not VLLM_OMNI_AVAILABLE:
                raise ImportError(
                    "vllm-omni not installed. Install with: pip install vllm-omni"
                )
            
            try:
                omni_kwargs = {
                    "model": self.model_name,
                    "stage_configs_path": "./qwen3_tts_config.yaml",
                    "log_stats": False,
                    "stage_init_timeout": 300,
                }
                if stage_configs_path:
                    omni_kwargs["stage_configs_path"] = stage_configs_path
                
                self.omni = Omni(**omni_kwargs)
                
                # Initialize sampling params (matching notebook)
                self.sampling_params = SamplingParams(
                    temperature=0.9,
                    top_p=0.8,
                    top_k=20,
                    max_tokens=1024,  # Match notebook - use 1024 not 2048
                    seed=42,
                    detokenize=False,
                    repetition_penalty=1.05,
                )
                self.sampling_params_list = [self.sampling_params]
                
            except Exception as e:
                raise RuntimeError(f"Failed to initialize vLLM Omni: {e}")
        else:
            # Initialize direct Qwen3TTSModel
            if not QWEN_TTS_AVAILABLE:
                raise ImportError(
                    "qwen_tts not installed. Install with: pip install qwen-tts"
                )
            
            # Convert device to device_map format (e.g., "cuda" -> "cuda:0")
            if device == "cuda":
                device_map = "cuda:0"
            elif device.startswith("cuda") and ":" not in device:
                device_map = f"{device}:0"
            else:
                device_map = device
            self.device = device_map
            
            # Convert dtype string to torch dtype
            dtype_map = {
                "bfloat16": torch.bfloat16,
                "float16": torch.float16,
                "float32": torch.float32,
            }
            torch_dtype = dtype_map.get(dtype, torch.bfloat16)
            
            # Initialize Qwen3TTSModel (matching notebook pattern)
            try:
                # Always use attn_implementation (defaults to "flash_attention_2" from __init__)
                self.tts_model = Qwen3TTSModel.from_pretrained(
                    self.model_name,
                    device_map=device_map,
                    dtype=torch_dtype,
                    attn_implementation=attn_implementation,
                )
            except Exception as e:
                raise RuntimeError(f"Failed to initialize Qwen3-TTS model: {e}")
    
    def reset_voice_assignments(self):
        """Reset cached speaker assignments (call at the start of each example/dataset).
        
        This ensures each example gets independent speaker assignments.
        When using a shared TTS provider across parallel workers, this is called
        per example to prevent assignments from leaking between examples.
        
        Note: Does NOT reset shared tracker if using one (to maintain usage across datasets).
        """
        # Use lock if shared tracker is being used (for thread-safety with parallel workers)
        lock_context = self._speaker_lock if self._speaker_lock else None
        
        def _reset():
            self._speaker_assignments = {}
            # Only reset local counter if not using shared tracker
            if not self._shared_voice_tracker:
                self._speaker_usage_count = {s: 0 for s in self.ALL_SPEAKERS}
        
        if lock_context:
            with lock_context:
                _reset()
        else:
            _reset()
    
    def get_voice_for_speaker(self, speaker: str, gender: Optional[str] = None) -> str:
        """Get consistent speaker ID for speaker based on gender. 
        Reuses same speaker ID for same speaker within the same example.
        Randomly selects from least-used speakers to ensure variety. 
        Thread-safe when using shared tracker.
        
        Note: For Qwen3-TTS, this returns a speaker name/ID, not a voice name.
        Note: Speaker assignments are reset per example via reset_voice_assignments().
        """
        # If we already assigned a speaker to this speaker in this example, reuse it
        if speaker in self._speaker_assignments:
            return self._speaker_assignments[speaker]
        
        # Use lock if shared tracker is being used
        lock_context = self._speaker_lock if self._speaker_lock else None
        
        def _select_speaker():
            # Assign a new speaker based on gender
            if gender:
                gender_lower = gender.lower().strip()
                if gender_lower in ["male", "man", "m"]:
                    # Choose from least used male speakers (randomize among equally-used speakers)
                    available_speakers = [s for s in self.MALE_SPEAKERS if s not in self._speaker_assignments.values()]
                    if not available_speakers:
                        available_speakers = self.MALE_SPEAKERS
                    
                    # Find minimum usage count
                    min_usage = min(self._speaker_usage_count[s] for s in available_speakers)
                    # Get all speakers with minimum usage
                    least_used_speakers = [s for s in available_speakers if self._speaker_usage_count[s] == min_usage]
                    # Randomly select from least-used speakers
                    speaker_id = random.choice(least_used_speakers)
                elif gender_lower in ["female", "woman", "f", "w"]:
                    # Choose from least used female speakers (randomize among equally-used speakers)
                    available_speakers = [s for s in self.FEMALE_SPEAKERS if s not in self._speaker_assignments.values()]
                    if not available_speakers:
                        available_speakers = self.FEMALE_SPEAKERS
                    
                    # Find minimum usage count
                    min_usage = min(self._speaker_usage_count[s] for s in available_speakers)
                    # Get all speakers with minimum usage
                    least_used_speakers = [s for s in available_speakers if self._speaker_usage_count[s] == min_usage]
                    # Randomly select from least-used speakers
                    speaker_id = random.choice(least_used_speakers)
                else:
                    # Unknown gender value - log warning and default based on speaker
                    print(f"⚠️  Warning: Unknown gender value '{gender}' for {speaker}, defaulting based on speaker role")
                    speakers = self.MALE_SPEAKERS if speaker == "speaker1" else self.FEMALE_SPEAKERS
                    speaker_id = random.choice(speakers)
            else:
                # Default: speaker1 gets male speaker, speaker2 gets female speaker - randomize
                speakers = self.MALE_SPEAKERS if speaker == "speaker1" else self.FEMALE_SPEAKERS
                speaker_id = random.choice(speakers)
            
            # Verify assignment matches gender (debug check)
            is_male_speaker = speaker_id in self.MALE_SPEAKERS
            is_female_speaker = speaker_id in self.FEMALE_SPEAKERS
            if gender:
                gender_lower = gender.lower().strip()
                expected_male = gender_lower in ["male", "man", "m"]
                expected_female = gender_lower in ["female", "woman", "f", "w"]
                if expected_male and not is_male_speaker:
                    print(f"⚠️  ERROR: Gender mismatch! {speaker} has gender '{gender}' but got female speaker '{speaker_id}'")
                elif expected_female and not is_female_speaker:
                    print(f"⚠️  ERROR: Gender mismatch! {speaker} has gender '{gender}' but got male speaker '{speaker_id}'")
            
            # Store the assignment and update usage count
            self._speaker_assignments[speaker] = speaker_id
            self._speaker_usage_count[speaker_id] += 1
            return speaker_id
        
        # Execute with lock if using shared tracker
        if lock_context:
            with lock_context:
                return _select_speaker()
        else:
            return _select_speaker()
    
    def _format_prompt_for_vllm(self, text: str) -> str:
        """Format text prompt for vLLM Omni (matching notebook pattern)."""
        return f"<|im_start|>assistant\n{text}<|im_end|>\n<|im_start|>assistant\n"
    
    def _synthesize_with_vllm(self, text: str, output_path: str, speaker: str, 
                               language: str = "English", instruct: Optional[str] = None) -> str:
        """Synthesize speech using vLLM Omni (single request)."""
        task_type = "CustomVoice"
        prompt = self._format_prompt_for_vllm(text)
        
        input_data = {
            "prompt": prompt,
            "additional_information": {
                "task_type": [task_type],
                "text": [text],
                "instruct": [instruct] if instruct else [""],
                "language": [language],
                "speaker": [speaker],
                "max_new_tokens": [1024],
            },
        }
        
        # Use lock for thread-safe model access
        with self._model_lock:
            omni_generator = self.omni.generate([input_data], self.sampling_params_list)
            
            for stage_outputs in omni_generator:
                for output in stage_outputs.request_output:
                    audio_tensor = output.multimodal_output["audio"]
                    audio_samplerate = output.multimodal_output["sr"].item()
                    
                    # Convert to numpy array and ensure correct format
                    audio_numpy = audio_tensor.float().detach().cpu().numpy()
                    
                    # Ensure audio is 1D (flatten if needed)
                    if audio_numpy.ndim > 1:
                        audio_numpy = audio_numpy.flatten()
                    
                    # Save audio file
                    output_ext = Path(output_path).suffix.lower()
                    if output_ext == ".mp3":
                        # Save as WAV first, then convert to MP3
                        import tempfile
                        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp_wav:
                            sf.write(tmp_wav.name, audio_numpy, samplerate=audio_samplerate, format="WAV")
                            try:
                                from pydub import AudioSegment
                                audio = AudioSegment.from_wav(tmp_wav.name)
                                audio.export(output_path, format="mp3")
                                Path(tmp_wav.name).unlink()
                            except ImportError:
                                Path(output_path).with_suffix(".wav").write_bytes(Path(tmp_wav.name).read_bytes())
                                Path(tmp_wav.name).unlink()
                                raise RuntimeError("MP3 output requires pydub. Install with: pip install pydub")
                    else:
                        sf.write(output_path, audio_numpy, samplerate=audio_samplerate, format="WAV")
                    
                    return output_path
        
        raise RuntimeError("No audio output received from vLLM Omni")
    
    def _batch_synthesize_with_vllm(self, texts: List[str], output_paths: List[str], 
                                    speakers: List[str], languages: List[str], 
                                    instructs: List[Optional[str]]) -> List[str]:
        """Batch synthesize multiple audio files using vLLM Omni.
        
        Processes in chunks to avoid IndexError with large batches.
        """
        task_type = "CustomVoice"
        
        # Use max_tokens from sampling_params to match notebook pattern
        max_new_tokens = self.sampling_params.max_tokens if hasattr(self.sampling_params, 'max_tokens') else 1024
        
        chunk_size = 16 # batch_size
        saved_paths = []
        
        # Use lock for thread-safe model access
        with self._model_lock:
            for chunk_start in range(0, len(texts), chunk_size):
                chunk_end = min(chunk_start + chunk_size, len(texts))
                chunk_texts = texts[chunk_start:chunk_end]
                chunk_output_paths = output_paths[chunk_start:chunk_end]
                chunk_speakers = speakers[chunk_start:chunk_end]
                chunk_languages = languages[chunk_start:chunk_end]
                chunk_instructs = instructs[chunk_start:chunk_end]
                
                # Build inputs for this chunk
                inputs = []
                for text, instruct, language, speaker in zip(chunk_texts, chunk_instructs, chunk_languages, chunk_speakers):
                    prompt = self._format_prompt_for_vllm(text)
                    inputs.append({
                        "prompt": prompt,
                        "additional_information": {
                            "task_type": [task_type],
                            "text": [text],
                            "instruct": [instruct] if instruct else [""],
                            "language": [language],
                            "speaker": [speaker],
                            "max_new_tokens": [max_new_tokens],
                        },
                    })
                
                # Process this chunk
                omni_generator = self.omni.generate(inputs, self.sampling_params_list)
                
                # Process outputs as they come (matching notebook pattern)
                chunk_saved_paths = []
                for stage_outputs in omni_generator:
                    for output in stage_outputs.request_output:
                        # Get the index within this chunk
                        if len(chunk_saved_paths) >= len(chunk_output_paths):
                            print(f"  ⚠️  Warning: Received more outputs than expected in chunk")
                            break
                        
                        output_path = chunk_output_paths[len(chunk_saved_paths)]
                        audio_tensor = output.multimodal_output["audio"]
                        audio_samplerate = output.multimodal_output["sr"].item()
                        
                        # Convert to numpy array and ensure correct format
                        audio_numpy = audio_tensor.float().detach().cpu().numpy()
                        
                        # Ensure audio is 1D (flatten if needed)
                        if audio_numpy.ndim > 1:
                            audio_numpy = audio_numpy.flatten()
                        
                        # Save audio file
                        output_ext = Path(output_path).suffix.lower()
                        if output_ext == ".mp3":
                            # Save as WAV first, then convert to MP3
                            import tempfile
                            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp_wav:
                                sf.write(tmp_wav.name, audio_numpy, samplerate=audio_samplerate, format="WAV")
                                try:
                                    from pydub import AudioSegment
                                    audio = AudioSegment.from_wav(tmp_wav.name)
                                    audio.export(output_path, format="mp3")
                                    Path(tmp_wav.name).unlink()
                                except ImportError:
                                    Path(output_path).with_suffix(".wav").write_bytes(Path(tmp_wav.name).read_bytes())
                                    Path(tmp_wav.name).unlink()
                                    raise RuntimeError("MP3 output requires pydub. Install with: pip install pydub")
                        else:
                            sf.write(output_path, audio_numpy, samplerate=audio_samplerate, format="WAV")
                        
                        chunk_saved_paths.append(output_path)
                
                if len(chunk_saved_paths) < len(chunk_output_paths):
                    raise RuntimeError(f"Chunk {chunk_start}-{chunk_end}: Expected {len(chunk_output_paths)} outputs but only received {len(chunk_saved_paths)}")
                
                saved_paths.extend(chunk_saved_paths)
            
            return saved_paths
    
    def synthesize(self, text: str, output_path: str, **kwargs) -> str:
        """Synthesize speech using Qwen3-TTS.
        
        Args:
            text: Text to synthesize
            output_path: Path to save audio file
            **kwargs:
                - speaker_voice or speaker: Speaker name/ID (required)
                - instructions or prompt or instruct: Tone/emotion instructions (optional)
                - language: Language code (optional, defaults to "English" for vLLM, "Auto" for direct)
        
        Returns:
            Path to generated audio file
        """
        # Get speaker ID (Qwen3-TTS uses speaker names/IDs, not voice names)
        # The generator may pass 'voice' or 'speaker_voice', but for Qwen3-TTS we need 'speaker'
        speaker_id = kwargs.get("speaker") or kwargs.get("speaker_voice") or kwargs.get("voice") or self.default_speaker
        
        # Get tone instructions if provided (Qwen3-TTS uses 'instruct' parameter)
        instructions = kwargs.get("instruct") or kwargs.get("instructions") or kwargs.get("prompt") or ""
        
        # Get language (defaults to "English" for vLLM, "Auto" for direct model)
        language = kwargs.get("language", "English" if self.use_vllm else "Auto")
        
        # Ensure output directory exists
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        
        if self.use_vllm:
            # Use vLLM Omni for synthesis
            return self._synthesize_with_vllm(
                text=text,
                output_path=output_path,
                speaker=speaker_id,
                language=language,
                instruct=instructions if instructions else None
            )
        else:
            # Use direct Qwen3TTSModel
            try:
                # Use lock for thread-safe model access (important for parallel workers)
                with self._model_lock:
                    # Generate speech using Qwen3-TTS generate_custom_voice method
                    # Returns (wavs, sr) tuple where wavs is a list of numpy arrays
                    wavs, sr = self.tts_model.generate_custom_voice(
                        text=text,
                        language=language,
                        speaker=speaker_id,
                        instruct=instructions if instructions else None,  # Omit if empty
                    )
                
                # Save the audio using soundfile
                # wavs is a list, take the first element for single inference
                if isinstance(wavs, list) and len(wavs) > 0:
                    audio_data = wavs[0]
                else:
                    audio_data = wavs
                
                # Determine output format from file extension
                output_ext = Path(output_path).suffix.lower()
                if output_ext == ".mp3":
                    # For MP3, we need to use a different library or convert
                    # Save as WAV first, then convert if needed
                    import tempfile
                    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp_wav:
                        sf.write(tmp_wav.name, audio_data, sr)
                        # Convert to MP3 using pydub if available
                        try:
                            from pydub import AudioSegment
                            audio = AudioSegment.from_wav(tmp_wav.name)
                            audio.export(output_path, format="mp3")
                            Path(tmp_wav.name).unlink()  # Delete temp file
                        except ImportError:
                            # If pydub not available, just save as WAV
                            Path(output_path).with_suffix(".wav").write_bytes(Path(tmp_wav.name).read_bytes())
                            Path(tmp_wav.name).unlink()
                            raise RuntimeError("MP3 output requires pydub. Install with: pip install pydub")
                else:
                    # Save as WAV or other format supported by soundfile
                    sf.write(output_path, audio_data, sr)
                
                return output_path
                
            except Exception as e:
                raise RuntimeError(f"Qwen3-TTS synthesis failed: {e}")
    
    def batch_synthesize(self, texts: list, output_paths: list, speakers: list, 
                        languages: Optional[list] = None, instructs: Optional[list] = None) -> list:
        """Batch synthesize multiple audio files using Qwen3-TTS.
        
        Args:
            texts: List of texts to synthesize
            output_paths: List of output file paths (must match texts length)
            speakers: List of speaker IDs (must match texts length)
            languages: Optional list of language codes (defaults to "English" for vLLM, "Auto" for direct)
            instructs: Optional list of tone/emotion instructions (can be empty strings)
        
        Returns:
            List of output file paths
        """
        if len(texts) != len(output_paths) or len(texts) != len(speakers):
            raise ValueError("texts, output_paths, and speakers must have the same length")
        
        # Default languages based on mode
        default_language = "English" if self.use_vllm else "Auto"
        if languages is None:
            languages = [default_language] * len(texts)
        elif len(languages) != len(texts):
            raise ValueError("languages must have the same length as texts")
        
        # Default instructs to None/empty if not provided
        if instructs is None:
            instructs = [None] * len(texts)
        elif len(instructs) != len(texts):
            raise ValueError("instructs must have the same length as texts")
        
        # Convert empty strings to None for instruct parameter
        processed_instructs = [instr if instr and instr.strip() else None for instr in instructs]
        
        # Ensure all output directories exist
        for output_path in output_paths:
            Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        
        if self.use_vllm:
            # Use vLLM Omni for batch synthesis
            return self._batch_synthesize_with_vllm(
                texts=texts,
                output_paths=output_paths,
                speakers=speakers,
                languages=languages,
                instructs=processed_instructs
            )
        else:
            # Use direct Qwen3TTSModel with batch processing (matching notebook pattern)
            # Process in batches - batch_size should match EXAMPLES_PER_BATCH * 8 (audios per example)
            # Default: 64 (8 examples * 8 sentences per example), but can be adjusted
            batch_size = 64  # 8 examples * 8 audios per example
            saved_paths = []
            
            try:
                # Use lock for thread-safe model access (important for parallel workers)
                with self._model_lock:
                    # Process in batches (default: 64 audios = 8 examples * 8 audios per example)
                    for batch_start in range(0, len(texts), batch_size):
                        batch_end = min(batch_start + batch_size, len(texts))
                        batch_texts = texts[batch_start:batch_end]
                        batch_speakers = speakers[batch_start:batch_end]
                        batch_languages = languages[batch_start:batch_end]
                        batch_instructs = processed_instructs[batch_start:batch_end]
                        batch_output_paths = output_paths[batch_start:batch_end]
                        
                        # Generate speech using Qwen3-TTS generate_custom_voice method (matching notebook)
                        # Returns (wavs, sr) tuple where wavs is a list of numpy arrays
                        wavs, sr = self.tts_model.generate_custom_voice(
                            text=batch_texts,
                            language=batch_languages,
                            speaker=batch_speakers,
                            instruct=batch_instructs,
                            max_new_tokens=1024,
                            top_p=0.8,
                            top_k=20,
                            temperature=0.9,
                            repetition_penalty=1.05
                        )
                        
                        # Save all audio files in this batch and immediately free CUDA memory
                        for i, output_path in enumerate(batch_output_paths):
                            # Get audio data for this item
                            if isinstance(wavs, list) and len(wavs) > i:
                                audio_data = wavs[i]
                            else:
                                # Fallback if wavs is not a list or doesn't have enough items
                                audio_data = wavs[0] if isinstance(wavs, list) else wavs
                            
                            # Convert to numpy if it's a torch tensor (move to CPU first)
                            if hasattr(audio_data, 'cpu'):
                                audio_data = audio_data.cpu().numpy()
                            elif hasattr(audio_data, 'numpy'):
                                audio_data = audio_data.numpy()
                            
                            # Determine output format from file extension
                            output_ext = Path(output_path).suffix.lower()
                            if output_ext == ".mp3":
                                # For MP3, we need to use a different library or convert
                                # Save as WAV first, then convert if needed
                                import tempfile
                                with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp_wav:
                                    sf.write(tmp_wav.name, audio_data, sr)
                                    # Convert to MP3 using pydub if available
                                    try:
                                        from pydub import AudioSegment
                                        audio = AudioSegment.from_wav(tmp_wav.name)
                                        audio.export(output_path, format="mp3")
                                        Path(tmp_wav.name).unlink()  # Delete temp file
                                    except ImportError:
                                        # If pydub not available, just save as WAV
                                        Path(output_path).with_suffix(".wav").write_bytes(Path(tmp_wav.name).read_bytes())
                                        Path(tmp_wav.name).unlink()
                                        raise RuntimeError("MP3 output requires pydub. Install with: pip install pydub")
                            else:
                                # Save as WAV or other format supported by soundfile
                                sf.write(output_path, audio_data, sr)
                            
                            saved_paths.append(output_path)
                        
                        # Explicitly delete audio data and clear CUDA cache after saving
                        del wavs
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                            torch.cuda.synchronize()
                
                return saved_paths
                
            except Exception as e:
                raise RuntimeError(f"Qwen3-TTS batch synthesis failed: {e}")


class LocalTTSProvider(TTSProvider):
    """Local TTS provider (placeholder for future implementation)."""
    
    def __init__(self, model: str = "tts"):
        self.model = model
        # This would be implemented with local models like Coqui TTS, etc.
    
    def synthesize(self, text: str, output_path: str, **kwargs) -> str:
        """Synthesize speech using local TTS model."""
        # Placeholder implementation
        # In production, this would use a local TTS library
        raise NotImplementedError("Local TTS provider not yet implemented. Use OpenAI TTS for now.")


class TTSFactory:
    """Factory for creating TTS providers."""
    
    _providers = {
        "openai": OpenAITTSProvider,
        "qwen3": Qwen3TTSProvider,
        "qwen3-tts": Qwen3TTSProvider,  # Alias
        "local": LocalTTSProvider,
    }
    
    @classmethod
    def create(cls, provider_name: str, config: Optional[Dict[str, Any]] = None) -> TTSProvider:
        """Create a TTS provider instance."""
        if provider_name not in cls._providers:
            raise ValueError(f"Unknown provider: {provider_name}. Available: {list(cls._providers.keys())}")
        
        provider_class = cls._providers[provider_name]
        config = config or {}
        return provider_class(**config)

