"""LLM Provider abstraction layer for flexible model usage."""
from abc import ABC, abstractmethod
from typing import Dict, Any, Optional
import os
from openai import OpenAI
import anthropic


class LLMProvider(ABC):
    """Abstract base class for LLM providers."""
    
    @abstractmethod
    def generate(self, prompt: str, **kwargs) -> str:
        """Generate text from a prompt."""
        pass


class OpenAIProvider(LLMProvider):
    """OpenAI API provider."""
    
    def __init__(self, model: str = "gpt-4o-mini", temperature: float = 0.8, max_tokens: int = 1000):
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("OPENAI_API_KEY not found in environment variables")
        self.client = OpenAI(api_key=api_key)
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
    
    def generate(self, prompt: str, **kwargs) -> str:
        """Generate text using OpenAI API."""
        temperature = kwargs.get("temperature", self.temperature)
        max_tokens = kwargs.get("max_tokens", self.max_tokens)
        model = kwargs.get("model", self.model)
        
        response = self.client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            temperature=temperature,
            max_tokens=max_tokens
        )
        
        # Store token usage for auditing (if available)
        if hasattr(response, 'usage') and response.usage:
            self._last_usage = {
                'model': model,
                'prompt_tokens': response.usage.prompt_tokens,
                'completion_tokens': response.usage.completion_tokens,
                'total_tokens': response.usage.total_tokens
            }
        else:
            self._last_usage = None
        
        return response.choices[0].message.content
    
    def get_last_usage(self) -> Optional[Dict[str, int]]:
        """Get token usage from the last API call."""
        return getattr(self, '_last_usage', None)
    
    def generate_with_audio(self, prompt: str, audio_files: list, **kwargs) -> str:
        """Generate text using OpenAI API with audio inputs (GPT-4o audio capability).
        
        GPT-4o supports audio inputs. Audio files are base64-encoded and included in the content block.
        Matches the format: model="gpt-4o-audio-preview", modalities=["text", "audio"]
        
        Args:
            prompt: Text prompt for the model
            audio_files: List of audio file paths (str)
            **kwargs: Additional arguments (temperature, max_tokens, model, audio_format)
        
        Returns:
            Generated text response
        """
        temperature = kwargs.get("temperature", self.temperature)
        max_tokens = kwargs.get("max_tokens", self.max_tokens)
        model = kwargs.get("model", "gpt-4o-audio-preview")  # GPT-4o audio preview model
        audio_format = kwargs.get("audio_format", "mp3")  # Default to mp3, can be wav, m4a, etc.
        
        from pathlib import Path
        import base64
        
        # Build content array - start with text prompt
        content = [{"type": "text", "text": prompt}]
        
        # Add audio files as base64-encoded data
        for audio_file in audio_files:
            if isinstance(audio_file, str):
                audio_path = Path(audio_file)
                if audio_path.exists():
                    # Read and encode audio file
                    with open(audio_path, "rb") as f:
                        audio_data = f.read()
                    
                    # Determine format from file extension
                    ext = audio_path.suffix.lower()
                    if ext == ".mp3":
                        file_format = "mp3"
                    elif ext == ".wav":
                        file_format = "wav"
                    elif ext == ".m4a":
                        file_format = "m4a"
                    else:
                        file_format = audio_format  # Use provided format or default
                    
                    # Base64 encode audio data
                    audio_b64 = base64.b64encode(audio_data).decode('utf-8')
                    
                    # Add to content block
                    content.append({
                        "type": "input_audio",
                        "input_audio": {
                            "data": audio_b64,
                            "format": file_format
                        }
                    })
        
        messages = [{"role": "user", "content": content}]
        
        try:
            response = self.client.chat.completions.create(
                model=model,
                modalities=["text", "audio"],
                audio={"voice": "alloy", "format": audio_format},  # Voice and format for audio output
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens
            )
            
            # Store token usage for auditing (if available)
            if hasattr(response, 'usage') and response.usage:
                self._last_usage = {
                    'model': model,
                    'prompt_tokens': response.usage.prompt_tokens,
                    'completion_tokens': response.usage.completion_tokens,
                    'total_tokens': response.usage.total_tokens
                }
            else:
                self._last_usage = None
            
            # Handle response - GPT-4o audio API returns audio output, transcript is in message.audio.transcript
            if response and response.choices and len(response.choices) > 0:
                message = response.choices[0].message
                
                # Check for audio output (transcript)
                if hasattr(message, 'audio') and message.audio and hasattr(message.audio, 'transcript'):
                    transcript = message.audio.transcript
                    if transcript:
                        return transcript
                
                # Fallback to text content if available
                if hasattr(message, 'content') and message.content:
                    return message.content
                
                # If neither available, raise error
                raise ValueError("API returned response but no transcript or content found. Check API response structure.")
            else:
                raise ValueError("API returned empty response")
        except Exception as e:
            raise ValueError(f"Error calling GPT-4o audio API: {e}. Please check that audio files are valid and the API supports the audio format.")


class AnthropicProvider(LLMProvider):
    """Anthropic Claude API provider."""
    
    def __init__(self, model: str = "claude-3-opus-20240229", temperature: float = 0.7, max_tokens: int = 2000):
        api_key = os.getenv("ANTHROPIC_API_KEY")
        if not api_key:
            raise ValueError("ANTHROPIC_API_KEY not found in environment variables")
        self.client = anthropic.Anthropic(api_key=api_key)
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
    
    def generate(self, prompt: str, **kwargs) -> str:
        """Generate text using Anthropic API."""
        temperature = kwargs.get("temperature", self.temperature)
        max_tokens = kwargs.get("max_tokens", self.max_tokens)
        model = kwargs.get("model", self.model)
        
        response = self.client.messages.create(
            model=model,
            max_tokens=max_tokens,
            temperature=temperature,
            messages=[{"role": "user", "content": prompt}]
        )
        return response.content[0].text


class QwenProvider(LLMProvider):
    """Qwen API provider."""
    
    def __init__(self, model: str = "qwen-plus", temperature: float = 0.7, max_tokens: int = 2000):
        api_key = os.getenv("QWEN_API_KEY")
        api_base = os.getenv("QWEN_API_BASE", "https://dashscope.aliyuncs.com/compatible-mode/v1")
        if not api_key:
            raise ValueError("QWEN_API_KEY not found in environment variables")
        
        # Use OpenAI-compatible client for Qwen
        self.client = OpenAI(api_key=api_key, base_url=api_base)
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
    
    def generate(self, prompt: str, **kwargs) -> str:
        """Generate text using Qwen API (OpenAI-compatible)."""
        temperature = kwargs.get("temperature", self.temperature)
        max_tokens = kwargs.get("max_tokens", self.max_tokens)
        model = kwargs.get("model", self.model)
        
        response = self.client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            temperature=temperature,
            max_tokens=max_tokens
        )
        return response.choices[0].message.content


class GeminiPortkeyProvider(LLMProvider):
    """Gemini via Portkey gateway for text-only evaluation."""

    def __init__(
        self,
        model: str = "@YOUR_PORTKEY_VIRTUAL_KEY/gemini-2.5-pro",
        temperature: float = 0.2,
        max_tokens: int = 1024,
        **kwargs: Any,
    ):
        from src.models.portkey_client import create_portkey_client

        self.client = create_portkey_client(kwargs)
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens

    def generate(self, prompt: str, **kwargs) -> str:
        """Generate text using Gemini via Portkey."""
        temperature = kwargs.get("temperature", self.temperature)
        max_tokens = kwargs.get("max_tokens", self.max_tokens)
        model = kwargs.get("model", self.model)

        response = self.client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            temperature=temperature,
            max_tokens=max_tokens,
        )

        if hasattr(response, "usage") and response.usage:
            self._last_usage = {
                "model": model,
                "prompt_tokens": response.usage.prompt_tokens,
                "completion_tokens": response.usage.completion_tokens,
                "total_tokens": response.usage.total_tokens,
            }
        else:
            self._last_usage = None

        return response.choices[0].message.content

    def get_last_usage(self) -> Optional[Dict[str, int]]:
        """Get token usage from the last API call."""
        return getattr(self, "_last_usage", None)


class VLLMTextProvider(LLMProvider):
    """Local Qwen (or compatible) model via vLLM for text-only inference.
    
    Supports Qwen2.5-Omni, Qwen3-Omni, and similar models in text-only mode:
    no audio input, just transcript + tone descriptions as text.
    Use --model qwen --model-name Qwen/Qwen3-Omni-30B-A3B-Instruct with text evaluator.
    """

    def __init__(
        self,
        model_name: str,
        temperature: float = 0.2,
        max_tokens: int = 1024,
        use_vllm: bool = True,
    ):
        self.model_name = model_name
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.use_vllm = use_vllm
        self._vllm_llm = None
        self._processor = None

    def _ensure_loaded(self):
        """Lazy-load vLLM and processor on first use."""
        if self._vllm_llm is not None:
            return
        print(f"Loading Qwen model for text-only evaluation: {self.model_name}")
        # Load processor for chat template (text-only)
        from transformers import AutoProcessor
        self._processor = AutoProcessor.from_pretrained(self.model_name)
        # Load vLLM
        if self.use_vllm:
            from vllm import LLM
            from vllm import SamplingParams
            self._vllm_llm = LLM(
                model=self.model_name,
                trust_remote_code=True,
            )
        else:
            self._vllm_llm = False  # Use transformers path if needed
        print("  ✓ Model loaded for text-only evaluation")

    def generate(self, prompt: str, **kwargs) -> str:
        """Generate text using local Qwen model (text-only, no audio)."""
        self._ensure_loaded()
        max_tokens = kwargs.get("max_tokens", self.max_tokens)
        conversation = [
            {"role": "user", "content": [{"type": "text", "text": prompt}]}
        ]
        text = self._processor.apply_chat_template(
            conversation,
            add_generation_prompt=True,
            tokenize=False,
        )
        if self._vllm_llm:
            from vllm import SamplingParams
            sampling_params = SamplingParams(
                max_tokens=max_tokens,
                temperature=self.temperature,
            )
            outputs = self._vllm_llm.generate([text], sampling_params)
            return outputs[0].outputs[0].text
        raise RuntimeError("vLLM not initialized; use_vllm=True required")


class LLMFactory:
    """Factory for creating LLM providers."""
    
    _providers = {
        "openai": OpenAIProvider,
        "anthropic": AnthropicProvider,
        "qwen": QwenProvider,
        "qwen-vllm": VLLMTextProvider,
        "gemini": GeminiPortkeyProvider,
    }
    
    @classmethod
    def create(cls, provider_name: str, config: Optional[Dict[str, Any]] = None) -> LLMProvider:
        """Create an LLM provider instance."""
        if provider_name not in cls._providers:
            raise ValueError(f"Unknown provider: {provider_name}. Available: {list(cls._providers.keys())}")
        
        provider_class = cls._providers[provider_name]
        config = config or {}
        return provider_class(**config)

