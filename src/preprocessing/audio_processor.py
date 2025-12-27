"""
Audio Preprocessing Pipeline for Voice Cloning.

Handles:
- Audio loading and format conversion
- Noise reduction
- Silence trimming
- Sample rate normalization
- Loudness normalization (EBU R128)
- Audio chunking for long files
- Quality validation
"""

import io
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

import librosa
import numpy as np
import soundfile as sf
import torch
import torchaudio
from loguru import logger

try:
    import noisereduce as nr
    NOISEREDUCE_AVAILABLE = True
except ImportError:
    NOISEREDUCE_AVAILABLE = False
    logger.warning("noisereduce not available, audio denoising will be skipped")

try:
    import pyloudnorm as pyln
    PYLOUDNORM_AVAILABLE = True
except ImportError:
    PYLOUDNORM_AVAILABLE = False
    logger.warning("pyloudnorm not available, loudness normalization will be skipped")

try:
    import webrtcvad
    WEBRTCVAD_AVAILABLE = True
except ImportError:
    WEBRTCVAD_AVAILABLE = False
    logger.warning("webrtcvad not available, using librosa for VAD")


@dataclass
class AudioConfig:
    """Audio processing configuration."""
    target_sr: int = 22050              # Target sample rate for TTS
    speaker_encoder_sr: int = 16000     # Sample rate for speaker encoder
    
    # Silence trimming
    trim_silence: bool = True
    silence_threshold_db: float = -40.0
    min_silence_duration_ms: int = 100
    
    # Noise reduction
    denoise: bool = True
    denoise_stationary: bool = True
    denoise_prop_decrease: float = 0.75
    
    # Loudness normalization
    normalize_loudness: bool = True
    target_lufs: float = -23.0
    
    # Chunking
    max_chunk_duration: float = 30.0    # Maximum seconds per chunk
    min_chunk_duration: float = 1.0     # Minimum seconds per chunk
    
    # Quality thresholds
    min_audio_duration: float = 1.0
    max_audio_duration: float = 3600.0  # 1 hour max
    min_snr_db: float = 10.0


class AudioProcessor:
    """
    Production-ready audio processor for voice cloning.
    
    Example:
        >>> processor = AudioProcessor()
        >>> audio, sr = processor.load_and_process("voice_sample.wav")
        >>> chunks = processor.chunk_audio(audio, sr)
    """

    def __init__(self, config: AudioConfig | None = None):
        """Initialize audio processor."""
        self.config = config or AudioConfig()
        
        # Initialize loudness meter
        if PYLOUDNORM_AVAILABLE:
            self.meter = pyln.Meter(self.config.target_sr)
        else:
            self.meter = None
        
        logger.info(f"AudioProcessor initialized (target_sr={self.config.target_sr})")

    def load_audio(
        self,
        source: str | Path | BinaryIO,
        target_sr: int | None = None
    ) -> tuple[np.ndarray, int]:
        """
        Load audio from file or bytes.
        
        Args:
            source: File path, Path object, or file-like object
            target_sr: Target sample rate (uses config if None)
            
        Returns:
            Tuple of (audio array, sample rate)
        """
        target_sr = target_sr or self.config.target_sr
        
        try:
            if isinstance(source, (str, Path)):
                audio, sr = librosa.load(source, sr=target_sr, mono=True)
            else:
                # File-like object (e.g., from upload)
                audio, sr = sf.read(source)
                if len(audio.shape) > 1:
                    audio = audio.mean(axis=1)  # Convert to mono
                if sr != target_sr:
                    audio = librosa.resample(audio, orig_sr=sr, target_sr=target_sr)
                    sr = target_sr
            
            logger.debug(f"Loaded audio: {len(audio)/sr:.2f}s at {sr}Hz")
            return audio.astype(np.float32), sr
            
        except Exception as e:
            logger.error(f"Failed to load audio: {e}")
            raise ValueError(f"Could not load audio: {e}")

    def validate_audio(self, audio: np.ndarray, sr: int) -> tuple[bool, str]:
        """
        Validate audio quality and duration.
        
        Returns:
            Tuple of (is_valid, message)
        """
        duration = len(audio) / sr
        
        # Check duration
        if duration < self.config.min_audio_duration:
            return False, f"Audio too short: {duration:.1f}s (min: {self.config.min_audio_duration}s)"
        
        if duration > self.config.max_audio_duration:
            return False, f"Audio too long: {duration:.1f}s (max: {self.config.max_audio_duration}s)"
        
        # Check for silence/empty audio
        rms = np.sqrt(np.mean(audio ** 2))
        if rms < 1e-6:
            return False, "Audio is silent or nearly silent"
        
        # Check for clipping
        max_amplitude = np.max(np.abs(audio))
        if max_amplitude > 0.99:
            logger.warning("Audio may be clipped (max amplitude > 0.99)")
        
        # Estimate SNR (simplified)
        if NOISEREDUCE_AVAILABLE and self.config.min_snr_db > 0:
            try:
                snr_estimate = self._estimate_snr(audio, sr)
                if snr_estimate < self.config.min_snr_db:
                    return False, f"Low audio quality (SNR: {snr_estimate:.1f}dB)"
            except Exception as e:
                logger.warning(f"SNR estimation failed: {e}")
        
        return True, "Audio valid"

    def _estimate_snr(self, audio: np.ndarray, sr: int) -> float:
        """Estimate signal-to-noise ratio."""
        # Use noise reduction to estimate noise
        noise_profile = nr.reduce_noise(
            y=audio, sr=sr, stationary=True, prop_decrease=1.0
        )
        noise = audio - noise_profile
        
        signal_power = np.mean(audio ** 2)
        noise_power = np.mean(noise ** 2)
        
        if noise_power < 1e-10:
            return 100.0  # Very clean signal
        
        snr = 10 * np.log10(signal_power / noise_power)
        return max(0.0, snr)

    def denoise(self, audio: np.ndarray, sr: int) -> np.ndarray:
        """Apply noise reduction."""
        if not NOISEREDUCE_AVAILABLE:
            logger.warning("Noise reduction skipped (noisereduce not available)")
            return audio
        
        if not self.config.denoise:
            return audio
        
        try:
            denoised = nr.reduce_noise(
                y=audio,
                sr=sr,
                stationary=self.config.denoise_stationary,
                prop_decrease=self.config.denoise_prop_decrease,
                n_fft=2048,
                hop_length=512,
            )
            logger.debug("Applied noise reduction")
            return denoised.astype(np.float32)
        except Exception as e:
            logger.warning(f"Noise reduction failed: {e}")
            return audio

    def trim_silence(
        self,
        audio: np.ndarray,
        sr: int,
        top_db: float | None = None
    ) -> np.ndarray:
        """Trim leading and trailing silence."""
        if not self.config.trim_silence:
            return audio
        
        top_db = top_db or abs(self.config.silence_threshold_db)
        
        try:
            # Use librosa's trim function
            trimmed, _ = librosa.effects.trim(
                audio,
                top_db=top_db,
                frame_length=2048,
                hop_length=512
            )
            
            removed_duration = (len(audio) - len(trimmed)) / sr
            if removed_duration > 0.1:
                logger.debug(f"Trimmed {removed_duration:.2f}s of silence")
            
            return trimmed
            
        except Exception as e:
            logger.warning(f"Silence trimming failed: {e}")
            return audio

    def normalize_loudness(
        self,
        audio: np.ndarray,
        sr: int,
        target_lufs: float | None = None
    ) -> np.ndarray:
        """Normalize audio loudness to target LUFS (EBU R128)."""
        if not self.config.normalize_loudness:
            return audio
        
        if not PYLOUDNORM_AVAILABLE:
            # Fallback to simple peak normalization
            max_val = np.max(np.abs(audio))
            if max_val > 0:
                audio = audio * (0.95 / max_val)
            return audio
        
        target_lufs = target_lufs or self.config.target_lufs
        
        try:
            # Create meter for this sample rate
            meter = pyln.Meter(sr)
            
            # Measure current loudness
            current_lufs = meter.integrated_loudness(audio)
            
            # Skip if audio is silent
            if current_lufs < -70:
                logger.warning("Audio too quiet for loudness normalization")
                return audio
            
            # Normalize
            normalized = pyln.normalize.loudness(audio, current_lufs, target_lufs)
            
            # Prevent clipping
            max_val = np.max(np.abs(normalized))
            if max_val > 0.99:
                normalized = normalized * (0.99 / max_val)
            
            logger.debug(f"Normalized loudness: {current_lufs:.1f} -> {target_lufs:.1f} LUFS")
            return normalized.astype(np.float32)
            
        except Exception as e:
            logger.warning(f"Loudness normalization failed: {e}")
            return audio

    def resample(
        self,
        audio: np.ndarray,
        orig_sr: int,
        target_sr: int
    ) -> np.ndarray:
        """Resample audio to target sample rate."""
        if orig_sr == target_sr:
            return audio
        
        resampled = librosa.resample(audio, orig_sr=orig_sr, target_sr=target_sr)
        logger.debug(f"Resampled: {orig_sr}Hz -> {target_sr}Hz")
        return resampled.astype(np.float32)

    def process(
        self,
        source: str | Path | BinaryIO,
        target_sr: int | None = None,
        validate: bool = True
    ) -> tuple[np.ndarray, int]:
        """
        Full audio processing pipeline.
        
        Args:
            source: Audio source (file path or bytes)
            target_sr: Target sample rate
            validate: Whether to validate audio quality
            
        Returns:
            Tuple of (processed audio, sample rate)
        """
        target_sr = target_sr or self.config.target_sr
        
        # Load audio
        audio, sr = self.load_audio(source, target_sr)
        
        # Validate
        if validate:
            is_valid, message = self.validate_audio(audio, sr)
            if not is_valid:
                raise ValueError(message)
        
        # Apply processing pipeline
        audio = self.denoise(audio, sr)
        audio = self.trim_silence(audio, sr)
        audio = self.normalize_loudness(audio, sr)
        
        return audio, sr

    def process_for_speaker_encoder(
        self,
        source: str | Path | BinaryIO | np.ndarray,
        source_sr: int | None = None
    ) -> np.ndarray:
        """
        Process audio specifically for speaker encoder.
        
        Speaker encoders typically expect 16kHz audio.
        """
        target_sr = self.config.speaker_encoder_sr
        
        if isinstance(source, np.ndarray):
            audio = source
            if source_sr and source_sr != target_sr:
                audio = self.resample(audio, source_sr, target_sr)
        else:
            audio, _ = self.process(source, target_sr=target_sr)
        
        return audio

    def chunk_audio(
        self,
        audio: np.ndarray,
        sr: int,
        max_duration: float | None = None,
        min_duration: float | None = None,
        overlap: float = 0.0
    ) -> list[np.ndarray]:
        """
        Split long audio into chunks.
        
        Uses VAD to find optimal split points.
        
        Args:
            audio: Audio array
            sr: Sample rate
            max_duration: Maximum chunk duration in seconds
            min_duration: Minimum chunk duration in seconds
            overlap: Overlap between chunks in seconds
            
        Returns:
            List of audio chunks
        """
        max_duration = max_duration or self.config.max_chunk_duration
        min_duration = min_duration or self.config.min_chunk_duration
        
        total_duration = len(audio) / sr
        
        # If audio is short enough, return as single chunk
        if total_duration <= max_duration:
            return [audio]
        
        chunks = []
        max_samples = int(max_duration * sr)
        min_samples = int(min_duration * sr)
        overlap_samples = int(overlap * sr)
        
        # Find silence points for natural chunking
        silence_points = self._find_silence_points(audio, sr)
        
        current_start = 0
        
        while current_start < len(audio):
            # Calculate ideal end point
            ideal_end = current_start + max_samples
            
            if ideal_end >= len(audio):
                # Last chunk
                chunk = audio[current_start:]
                if len(chunk) >= min_samples:
                    chunks.append(chunk)
                break
            
            # Find best split point near ideal end
            best_split = self._find_best_split(
                silence_points, current_start + min_samples, ideal_end
            )
            
            if best_split is None:
                best_split = ideal_end
            
            chunk = audio[current_start:best_split]
            chunks.append(chunk)
            
            # Move to next chunk (with overlap if specified)
            current_start = best_split - overlap_samples
        
        logger.info(f"Split audio into {len(chunks)} chunks")
        return chunks

    def _find_silence_points(
        self,
        audio: np.ndarray,
        sr: int,
        frame_duration_ms: int = 30
    ) -> list[int]:
        """Find points in audio where there is silence (good for splitting)."""
        silence_points = []
        
        # Calculate frame size
        frame_size = int(sr * frame_duration_ms / 1000)
        threshold = 10 ** (self.config.silence_threshold_db / 20)
        
        for i in range(0, len(audio) - frame_size, frame_size):
            frame = audio[i:i + frame_size]
            rms = np.sqrt(np.mean(frame ** 2))
            
            if rms < threshold:
                silence_points.append(i + frame_size // 2)
        
        return silence_points

    def _find_best_split(
        self,
        silence_points: list[int],
        min_pos: int,
        max_pos: int
    ) -> int | None:
        """Find the best silence point within the given range."""
        valid_points = [p for p in silence_points if min_pos <= p <= max_pos]
        
        if not valid_points:
            return None
        
        # Prefer points closer to max_pos (longer chunks)
        return max(valid_points)

    def save_audio(
        self,
        audio: np.ndarray,
        path: str | Path,
        sr: int | None = None,
        format: str = "wav"
    ) -> Path:
        """Save audio to file."""
        sr = sr or self.config.target_sr
        path = Path(path)
        
        # Ensure directory exists
        path.parent.mkdir(parents=True, exist_ok=True)
        
        sf.write(path, audio, sr, format=format)
        logger.debug(f"Saved audio to {path}")
        
        return path

    def audio_to_bytes(
        self,
        audio: np.ndarray,
        sr: int | None = None,
        format: str = "wav"
    ) -> bytes:
        """Convert audio array to bytes."""
        sr = sr or self.config.target_sr
        
        buffer = io.BytesIO()
        sf.write(buffer, audio, sr, format=format)
        buffer.seek(0)
        
        return buffer.read()

    def compute_mel_spectrogram(
        self,
        audio: np.ndarray,
        sr: int,
        n_fft: int = 1024,
        hop_length: int = 256,
        n_mels: int = 80,
        fmin: float = 0.0,
        fmax: float = 8000.0
    ) -> np.ndarray:
        """Compute mel spectrogram for audio."""
        mel = librosa.feature.melspectrogram(
            y=audio,
            sr=sr,
            n_fft=n_fft,
            hop_length=hop_length,
            n_mels=n_mels,
            fmin=fmin,
            fmax=fmax,
            power=2.0
        )
        
        # Convert to log scale
        mel_db = librosa.power_to_db(mel, ref=np.max)
        
        return mel_db

    def compute_mel_spectrogram_torch(
        self,
        audio: torch.Tensor,
        sr: int,
        n_fft: int = 1024,
        hop_length: int = 256,
        n_mels: int = 80,
        fmin: float = 0.0,
        fmax: float = 8000.0
    ) -> torch.Tensor:
        """Compute mel spectrogram using torchaudio (GPU-compatible)."""
        mel_transform = torchaudio.transforms.MelSpectrogram(
            sample_rate=sr,
            n_fft=n_fft,
            hop_length=hop_length,
            n_mels=n_mels,
            f_min=fmin,
            f_max=fmax,
            power=2.0
        )
        
        if audio.device.type == 'cuda':
            mel_transform = mel_transform.to(audio.device)
        
        mel = mel_transform(audio)
        
        # Convert to log scale
        mel_db = torchaudio.transforms.AmplitudeToDB()(mel)
        
        return mel_db


def create_processor(config: dict | None = None) -> AudioProcessor:
    """Factory function to create audio processor."""
    if config:
        audio_config = AudioConfig(**config)
    else:
        audio_config = AudioConfig()
    return AudioProcessor(audio_config)
