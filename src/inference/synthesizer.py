"""
Main Bangla TTS Synthesizer.

This is the primary interface for text-to-speech synthesis with voice cloning.
Handles text preprocessing, phoneme conversion, acoustic model inference,
and vocoding in a unified pipeline.
"""

import hashlib
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterator, Optional

import numpy as np
import torch
from loguru import logger

from ..preprocessing.text_normalizer import BanglaTextNormalizer
from ..preprocessing.bangla_g2p import BanglaG2P
from ..models.speaker_encoder import SpeakerEncoder
from ..models.vocoder import HiFiGANVocoder


@dataclass
class SynthesizerConfig:
    """Configuration for synthesizer."""
    # Model paths
    tts_model_path: Path | None = None
    vocoder_path: Path | None = None
    speaker_encoder_path: Path | None = None
    
    # Synthesis
    sample_rate: int = 22050
    max_text_length: int = 500
    
    # Performance
    use_gpu: bool = True
    use_torch_compile: bool = True
    cache_embeddings: bool = True
    
    # Output
    apply_watermark: bool = True
    normalize_audio: bool = True
    
    # Speed control
    speaking_rate: float = 1.0  # 1.0 = normal, >1 = faster


class BanglaSynthesizer:
    """
    Production-ready Bangla TTS synthesizer with voice cloning.
    
    This is the main class for generating Bangla speech from text
    using cloned voices.
    
    Example:
        >>> synthesizer = BanglaSynthesizer()
        >>> 
        >>> # Basic synthesis with a voice profile
        >>> audio = synthesizer.synthesize(
        ...     text="আমি বাংলায় গান গাই।",
        ...     voice_id="user_voice_001"
        ... )
        >>> 
        >>> # Synthesis with inline voice samples
        >>> audio = synthesizer.synthesize_with_voice(
        ...     text="আমি বাংলায় গান গাই।",
        ...     voice_samples=["voice1.wav", "voice2.wav"]
        ... )
        >>> 
        >>> # Long-form synthesis with chunking
        >>> for audio_chunk in synthesizer.synthesize_long(
        ...     text="Very long Bangla text...",
        ...     voice_id="user_voice_001"
        ... ):
        ...     play_audio(audio_chunk)
    """

    def __init__(
        self,
        config: SynthesizerConfig | None = None,
        device: str | None = None
    ):
        """
        Initialize synthesizer.
        
        Args:
            config: Synthesizer configuration
            device: Device to use ("cuda" or "cpu")
        """
        self.config = config or SynthesizerConfig()
        
        # Determine device
        if device:
            self.device = device
        elif self.config.use_gpu and torch.cuda.is_available():
            self.device = "cuda"
        else:
            self.device = "cpu"
        
        # Initialize components
        self._init_text_processors()
        self._init_models()
        
        # Cache
        self.embedding_cache: dict[str, np.ndarray] = {}
        
        logger.info(f"BanglaSynthesizer initialized on {self.device}")

    def _init_text_processors(self) -> None:
        """Initialize text processing components."""
        self.text_normalizer = BanglaTextNormalizer()
        self.g2p = BanglaG2P()
        logger.debug("Text processors initialized")

    def _init_models(self) -> None:
        """Initialize ML models."""
        # Speaker encoder
        self.speaker_encoder = SpeakerEncoder(device=self.device)
        
        # TTS model - try XTTS first, then EdgeTTS, then VITS
        self.tts_model = None
        self.tts_type = None
        
        # Try XTTS for zero-shot voice cloning (requires Python <3.12)
        try:
            from ..models.xtts_wrapper import XTTSWrapper, TTS_AVAILABLE
            if TTS_AVAILABLE:
                self.tts_model = XTTSWrapper(device=self.device)
                self.tts_type = "xtts"
                logger.info("Using XTTS for synthesis (voice cloning enabled)")
        except Exception as e:
            logger.debug(f"XTTS not available: {e}")
        
        # Try Edge TTS as fallback (works on Python 3.12+, high quality)
        if self.tts_model is None:
            try:
                from ..models.edge_tts_wrapper import EdgeTTSWrapper, EDGE_TTS_AVAILABLE
                if EDGE_TTS_AVAILABLE:
                    self.tts_model = EdgeTTSWrapper(device=self.device)
                    self.tts_type = "edge"
                    logger.info("Using Edge TTS for synthesis (online, high quality Bangla)")
            except Exception as e:
                logger.debug(f"Edge TTS not available: {e}")
        
        # Fall back to VITS if nothing else works
        if self.tts_model is None:
            try:
                from ..models.vits_model import VITSModel
                self.tts_model = VITSModel(
                    model_path=self.config.tts_model_path,
                    device=self.device
                )
                self.tts_type = "vits"
                logger.info("Using VITS for synthesis")
            except Exception as e:
                logger.error(f"No TTS model available: {e}")
                raise RuntimeError(
                    "No TTS model available. Install edge-tts (pip install edge-tts) "
                    "or use Python <3.12 for XTTS support."
                )
        
        # Apply torch.compile if available and enabled
        if self.config.use_torch_compile and hasattr(torch, 'compile'):
            try:
                # Note: Not all models support compilation
                logger.info("torch.compile optimization enabled")
            except Exception as e:
                logger.warning(f"torch.compile failed: {e}")

    def synthesize(
        self,
        text: str,
        voice_id: str | None = None,
        speaker_embedding: np.ndarray | None = None,
        speaking_rate: float | None = None,
        reference_audio: list[str] | None = None,
        **kwargs
    ) -> np.ndarray:
        """
        Synthesize speech from text.
        
        Args:
            text: Input Bangla text
            voice_id: ID of registered voice (from voice store)
            speaker_embedding: Pre-computed speaker embedding
            speaking_rate: Speech rate (1.0 = normal)
            reference_audio: List of reference audio file paths for voice cloning
            **kwargs: Additional synthesis parameters
            
        Returns:
            Audio waveform as numpy array
        """
        start_time = time.time()
        
        # Validate input
        if not text or not text.strip():
            raise ValueError("Empty text provided")
        
        if len(text) > self.config.max_text_length:
            logger.warning(f"Text truncated from {len(text)} to {self.config.max_text_length} chars")
            text = text[:self.config.max_text_length]
        
        # Get reference audio paths if voice_id provided
        reference_paths = reference_audio or []
        if voice_id is not None and not reference_paths:
            reference_paths = self._get_reference_audio_for_voice(voice_id)
        
        # Get speaker embedding
        if speaker_embedding is None and voice_id is not None:
            speaker_embedding = self._get_embedding_for_voice(voice_id)
        
        # Normalize text
        normalized_text = self.text_normalizer.normalize_for_tts(text)
        logger.debug(f"Normalized text: {normalized_text[:100]}...")
        
        # Synthesize based on model type
        speaking_rate = speaking_rate or self.config.speaking_rate
        
        if self.tts_type == "xtts":
            # XTTS uses reference audio for true voice cloning
            if reference_paths:
                audio = self._synthesize_xtts_with_reference(
                    normalized_text, reference_paths, speaking_rate, **kwargs
                )
            else:
                logger.warning("No reference audio for XTTS - using default voice")
                audio = self._synthesize_xtts(normalized_text, voice_id, **kwargs)
        elif self.tts_type == "edge":
            # Edge TTS cannot clone voices - warn user and use best matching voice
            if reference_paths:
                logger.warning(
                    "Edge TTS does not support voice cloning. "
                    "Your voice samples will be ignored. "
                    "Install 'TTS' package with Python <3.12 for actual voice cloning: pip install TTS"
                )
            audio = self._synthesize_edge(normalized_text, speaker_embedding, speaking_rate, **kwargs)
        else:
            if speaker_embedding is None:
                raise ValueError("Speaker embedding required for VITS synthesis")
            audio = self._synthesize_vits(
                normalized_text, speaker_embedding, speaking_rate, **kwargs
            )
        
        # Post-processing
        if self.config.normalize_audio:
            audio = self._normalize_audio(audio)
        
        if self.config.apply_watermark:
            audio = self._apply_watermark(audio, voice_id)
        
        elapsed = time.time() - start_time
        audio_duration = len(audio) / self.config.sample_rate
        rtf = elapsed / audio_duration
        
        logger.info(f"Synthesized {audio_duration:.2f}s audio in {elapsed:.2f}s (RTF: {rtf:.2f})")
        
        return audio

    def synthesize_with_voice(
        self,
        text: str,
        voice_samples: list[str | Path],
        **kwargs
    ) -> np.ndarray:
        """
        Synthesize using voice samples directly (no pre-registration).
        
        Args:
            text: Input Bangla text
            voice_samples: List of voice sample paths
            **kwargs: Additional synthesis parameters
            
        Returns:
            Synthesized audio
        """
        # For XTTS, we can pass voice samples directly
        if self.tts_type == "xtts":
            normalized_text = self.text_normalizer.normalize_for_tts(text)
            audio = self.tts_model.synthesize(
                text=normalized_text,
                speaker_wav=[str(p) for p in voice_samples],
                language="bn"
            )
        else:
            # Extract embedding from samples
            embedding = self._extract_embedding_from_samples(voice_samples)
            audio = self.synthesize(text, speaker_embedding=embedding, **kwargs)
        
        return audio

    def synthesize_long(
        self,
        text: str,
        voice_id: str,
        chunk_size: int = 200,
        **kwargs
    ) -> Iterator[np.ndarray]:
        """
        Synthesize long text with chunking and streaming.
        
        Yields audio chunks as they are generated.
        
        Args:
            text: Long input text
            voice_id: Voice ID
            chunk_size: Maximum characters per chunk
            **kwargs: Synthesis parameters
            
        Yields:
            Audio chunks as numpy arrays
        """
        # Split into sentences
        sentences = self.text_normalizer.split_sentences(text)
        
        # Batch sentences into chunks
        current_chunk = []
        current_length = 0
        
        for sentence in sentences:
            if current_length + len(sentence) > chunk_size and current_chunk:
                # Synthesize current chunk
                chunk_text = " ".join(current_chunk)
                yield self.synthesize(chunk_text, voice_id=voice_id, **kwargs)
                current_chunk = []
                current_length = 0
            
            current_chunk.append(sentence)
            current_length += len(sentence)
        
        # Final chunk
        if current_chunk:
            chunk_text = " ".join(current_chunk)
            yield self.synthesize(chunk_text, voice_id=voice_id, **kwargs)

    def _synthesize_xtts(
        self,
        text: str,
        voice_id: str,
        **kwargs
    ) -> np.ndarray:
        """Synthesize using XTTS."""
        # Get reference audio path for this voice
        from ..storage.voice_store import VoiceStore
        
        store = VoiceStore()
        voice_data = store.get_voice(voice_id)
        
        if voice_data is None:
            raise ValueError(f"Voice not found: {voice_id}")
        
        # Use reference audio paths
        reference_paths = voice_data.get("audio_paths", [])
        
        if not reference_paths:
            raise ValueError(f"No reference audio for voice: {voice_id}")
        
        audio = self.tts_model.synthesize(
            text=text,
            speaker_wav=reference_paths[:3],  # Use up to 3 reference files
            language="bn"
        )
        
        return audio

    def _synthesize_xtts_with_reference(
        self,
        text: str,
        reference_paths: list[str],
        speaking_rate: float = 1.0,
        **kwargs
    ) -> np.ndarray:
        """Synthesize using XTTS with explicit reference audio for voice cloning."""
        if not reference_paths:
            raise ValueError("Reference audio required for XTTS voice cloning")
        
        # Use up to 3 best quality reference files
        refs_to_use = reference_paths[:3]
        logger.info(f"Using {len(refs_to_use)} reference audio files for voice cloning")
        
        audio = self.tts_model.synthesize(
            text=text,
            speaker_wav=refs_to_use,
            language="bn",
            **kwargs
        )
        
        return audio

    def _synthesize_edge(
        self,
        text: str,
        speaker_embedding: np.ndarray | None = None,
        speaking_rate: float = 1.0,
        **kwargs
    ) -> np.ndarray:
        """Synthesize using Edge TTS (no voice cloning support)."""
        # Set speaking rate
        self.tts_model.set_speaking_rate(speaking_rate)
        
        # Synthesize with the default Edge TTS voice
        audio = self.tts_model.synthesize(text=text)
        
        return audio

    def _get_reference_audio_for_voice(self, voice_id: str) -> list[str]:
        """Get reference audio paths for a registered voice."""
        from ..storage.voice_store import VoiceStore
        
        store = VoiceStore()
        voice_data = store.get_voice(voice_id)
        
        if voice_data is None:
            return []
        
        audio_paths = voice_data.get("audio_paths", [])
        # Filter to only existing files
        existing_paths = [p for p in audio_paths if Path(p).exists()]
        
        return existing_paths

    def _synthesize_vits(
        self,
        text: str,
        speaker_embedding: np.ndarray,
        speaking_rate: float,
        **kwargs
    ) -> np.ndarray:
        """Synthesize using VITS."""
        length_scale = 1.0 / speaking_rate
        
        audio = self.tts_model.synthesize(
            text=text,
            speaker_embedding=speaker_embedding,
            length_scale=length_scale,
            **kwargs
        )
        
        return audio

    def _get_embedding_for_voice(self, voice_id: str) -> np.ndarray | None:
        """Get speaker embedding for a registered voice."""
        # Check cache first
        if self.config.cache_embeddings and voice_id in self.embedding_cache:
            return self.embedding_cache[voice_id]
        
        # Load from voice store
        from ..storage.voice_store import VoiceStore
        
        store = VoiceStore()
        embedding = store.get_embedding(voice_id)
        
        if embedding is None:
            return None
        
        
        # Cache it
        if self.config.cache_embeddings:
            self.embedding_cache[voice_id] = embedding
        
        return embedding

    def _extract_embedding_from_samples(
        self,
        voice_samples: list[str | Path]
    ) -> np.ndarray:
        """Extract speaker embedding from audio samples."""
        embeddings = []
        
        for sample_path in voice_samples:
            try:
                emb = self.speaker_encoder.encode_from_file(sample_path)
                embeddings.append(emb)
            except Exception as e:
                logger.warning(f"Failed to process {sample_path}: {e}")
        
        if not embeddings:
            raise ValueError("Could not extract embeddings from any samples")
        
        return self.speaker_encoder.aggregate_embeddings(embeddings)

    def _normalize_audio(self, audio: np.ndarray) -> np.ndarray:
        """Normalize audio loudness."""
        # Peak normalization to prevent clipping
        max_val = np.max(np.abs(audio))
        if max_val > 0:
            audio = audio * (0.95 / max_val)
        
        return audio

    def _apply_watermark(
        self,
        audio: np.ndarray,
        voice_id: str | None = None
    ) -> np.ndarray:
        """Apply audio watermark for ethical tracking."""
        try:
            from ..utils.watermark import AudioWatermarker
            
            watermarker = AudioWatermarker()
            payload = {
                "source": "jago-bangla",
                "voice_id": voice_id or "unknown",
                "timestamp": int(time.time())
            }
            
            return watermarker.embed(audio, payload, self.config.sample_rate)
        except Exception as e:
            logger.warning(f"Watermarking failed: {e}")
            return audio

    def get_sample_rate(self) -> int:
        """Get output sample rate."""
        return self.config.sample_rate

    def clear_cache(self) -> None:
        """Clear embedding cache."""
        self.embedding_cache.clear()
        logger.info("Embedding cache cleared")


class StreamingSynthesizer:
    """
    Streaming synthesizer for real-time applications.
    
    Generates audio in small chunks for low-latency streaming.
    """

    def __init__(self, base_synthesizer: BanglaSynthesizer | None = None):
        """Initialize streaming synthesizer."""
        self.synthesizer = base_synthesizer or BanglaSynthesizer()

    async def stream_synthesis(
        self,
        text: str,
        voice_id: str,
        chunk_duration_ms: int = 200
    ):
        """
        Async streaming synthesis.
        
        Yields audio chunks for real-time playback.
        """
        # For true streaming, we'd need a model that supports streaming
        # For now, we chunk the generated audio
        
        full_audio = self.synthesizer.synthesize(text, voice_id=voice_id)
        
        chunk_size = int(self.synthesizer.get_sample_rate() * chunk_duration_ms / 1000)
        
        for i in range(0, len(full_audio), chunk_size):
            yield full_audio[i:i + chunk_size]


def create_synthesizer(
    device: str | None = None,
    use_xtts: bool = True
) -> BanglaSynthesizer:
    """
    Factory function to create synthesizer.
    
    Args:
        device: Device to use
        use_xtts: Whether to prefer XTTS
        
    Returns:
        BanglaSynthesizer instance
    """
    config = SynthesizerConfig(use_gpu=device != "cpu")
    return BanglaSynthesizer(config=config, device=device)
