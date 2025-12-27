"""
Audio Watermarking for synthesized speech.

Provides:
1. Invisible audio watermarks for tracking
2. Watermark detection and verification
3. Robust watermarking using spread spectrum
"""

import hashlib
import struct
from typing import Tuple

import numpy as np
from loguru import logger


class AudioWatermark:
    """
    Audio watermarking using spread spectrum technique.
    
    Embeds invisible watermarks in audio that:
    - Are imperceptible to listeners
    - Survive common audio processing
    - Can identify the source of synthesis
    
    Example:
        >>> watermark = AudioWatermark(secret_key="my_secret")
        >>> 
        >>> # Add watermark
        >>> watermarked = watermark.embed(audio, "user123_voice456")
        >>> 
        >>> # Detect watermark
        >>> payload, confidence = watermark.detect(watermarked)
        >>> print(f"Payload: {payload}, Confidence: {confidence}")
    """

    def __init__(
        self,
        secret_key: str = "bangla_voice_clone_watermark",
        strength: float = 0.01,
        sample_rate: int = 24000
    ):
        """
        Initialize watermark.
        
        Args:
            secret_key: Secret key for watermark generation
            strength: Watermark strength (0.001-0.1, higher = more robust but audible)
            sample_rate: Audio sample rate
        """
        self.secret_key = secret_key
        self.strength = strength
        self.sample_rate = sample_rate
        
        # Watermark parameters
        self.chip_rate = 100  # Chips per bit
        self.bit_duration = 0.1  # Seconds per bit
        self.carrier_freq = 15000  # Hz (high frequency, less audible)

    def embed(self, audio: np.ndarray, payload: str) -> np.ndarray:
        """
        Embed watermark in audio.
        
        Args:
            audio: Audio signal as numpy array
            payload: Payload string to embed (max 32 bytes)
            
        Returns:
            Watermarked audio
        """
        if len(payload) > 32:
            payload = payload[:32]
        
        # Pad payload to fixed length
        payload_bytes = payload.encode("utf-8")[:32].ljust(32, b"\x00")
        
        # Generate spreading sequence from secret key
        spread_seq = self._generate_spread_sequence(len(audio))
        
        # Encode payload as bits
        payload_bits = self._bytes_to_bits(payload_bytes)
        
        # Spread payload across audio
        watermark = self._spread_payload(payload_bits, len(audio))
        
        # Modulate with spread sequence
        watermark = watermark * spread_seq
        
        # Apply frequency shaping (high frequency)
        watermark = self._apply_carrier(watermark)
        
        # Scale and add to audio
        watermark = watermark * self.strength * np.max(np.abs(audio))
        
        watermarked = audio + watermark
        
        # Prevent clipping
        watermarked = np.clip(watermarked, -1.0, 1.0)
        
        logger.debug(f"Watermark embedded: {len(payload)} bytes")
        return watermarked

    def detect(self, audio: np.ndarray) -> Tuple[str, float]:
        """
        Detect and extract watermark from audio.
        
        Args:
            audio: Potentially watermarked audio
            
        Returns:
            Tuple of (extracted_payload, confidence_score)
        """
        # Generate expected spreading sequence
        spread_seq = self._generate_spread_sequence(len(audio))
        
        # Demodulate carrier
        demodulated = self._demodulate_carrier(audio)
        
        # Correlate with spread sequence
        correlated = demodulated * spread_seq
        
        # Extract bits
        extracted_bits = self._despread_payload(correlated, 32 * 8)
        
        # Convert to bytes
        extracted_bytes = self._bits_to_bytes(extracted_bits)
        
        # Compute confidence
        confidence = self._compute_confidence(correlated, extracted_bits)
        
        # Decode payload
        try:
            payload = extracted_bytes.rstrip(b"\x00").decode("utf-8", errors="replace")
        except Exception:
            payload = ""
        
        return payload, confidence

    def verify(self, audio: np.ndarray, expected_payload: str) -> Tuple[bool, float]:
        """
        Verify watermark matches expected payload.
        
        Args:
            audio: Audio to verify
            expected_payload: Expected payload string
            
        Returns:
            Tuple of (is_match, confidence_score)
        """
        detected, confidence = self.detect(audio)
        is_match = detected.strip() == expected_payload.strip()
        return is_match, confidence

    def _generate_spread_sequence(self, length: int) -> np.ndarray:
        """Generate pseudo-random spreading sequence."""
        # Use secret key as seed
        seed = int(hashlib.sha256(self.secret_key.encode()).hexdigest()[:8], 16)
        rng = np.random.RandomState(seed)
        
        # Generate binary sequence (-1, 1)
        sequence = rng.randint(0, 2, length) * 2 - 1
        return sequence.astype(np.float32)

    def _bytes_to_bits(self, data: bytes) -> np.ndarray:
        """Convert bytes to bit array."""
        bits = []
        for byte in data:
            for i in range(8):
                bits.append((byte >> (7 - i)) & 1)
        return np.array(bits, dtype=np.float32)

    def _bits_to_bytes(self, bits: np.ndarray) -> bytes:
        """Convert bit array to bytes."""
        bytes_list = []
        for i in range(0, len(bits), 8):
            byte = 0
            for j in range(8):
                if i + j < len(bits):
                    byte = (byte << 1) | int(bits[i + j] > 0.5)
                else:
                    byte = byte << 1
            bytes_list.append(byte)
        return bytes(bytes_list)

    def _spread_payload(self, bits: np.ndarray, audio_length: int) -> np.ndarray:
        """Spread payload bits across audio length."""
        samples_per_bit = audio_length // len(bits)
        
        watermark = np.zeros(audio_length, dtype=np.float32)
        for i, bit in enumerate(bits):
            start = i * samples_per_bit
            end = start + samples_per_bit
            value = 1.0 if bit else -1.0
            watermark[start:end] = value
        
        return watermark

    def _despread_payload(self, correlated: np.ndarray, num_bits: int) -> np.ndarray:
        """Extract bits from correlated signal."""
        samples_per_bit = len(correlated) // num_bits
        
        bits = np.zeros(num_bits, dtype=np.float32)
        for i in range(num_bits):
            start = i * samples_per_bit
            end = start + samples_per_bit
            bits[i] = 1.0 if np.mean(correlated[start:end]) > 0 else 0.0
        
        return bits

    def _apply_carrier(self, signal: np.ndarray) -> np.ndarray:
        """Modulate signal with high-frequency carrier."""
        t = np.arange(len(signal)) / self.sample_rate
        carrier = np.sin(2 * np.pi * self.carrier_freq * t)
        return signal * carrier

    def _demodulate_carrier(self, signal: np.ndarray) -> np.ndarray:
        """Demodulate signal from carrier."""
        t = np.arange(len(signal)) / self.sample_rate
        carrier = np.sin(2 * np.pi * self.carrier_freq * t)
        
        # Multiply and low-pass filter
        demodulated = signal * carrier
        
        # Simple moving average as low-pass
        window_size = int(self.sample_rate / self.carrier_freq * 2)
        if window_size > 1:
            kernel = np.ones(window_size) / window_size
            demodulated = np.convolve(demodulated, kernel, mode="same")
        
        return demodulated

    def _compute_confidence(self, correlated: np.ndarray, bits: np.ndarray) -> float:
        """Compute detection confidence score."""
        samples_per_bit = len(correlated) // len(bits)
        
        # Compute correlation strength per bit
        correlations = []
        for i in range(len(bits)):
            start = i * samples_per_bit
            end = start + samples_per_bit
            segment = correlated[start:end]
            correlation = np.abs(np.mean(segment))
            correlations.append(correlation)
        
        # Average correlation as confidence
        confidence = np.mean(correlations)
        
        # Normalize to 0-1 range (approximate)
        confidence = min(1.0, confidence / 0.1)
        
        return float(confidence)


# Convenience functions

def add_watermark(
    audio: np.ndarray,
    payload: str,
    secret_key: str = "bangla_voice_clone",
    strength: float = 0.01
) -> np.ndarray:
    """
    Add watermark to audio.
    
    Args:
        audio: Audio signal
        payload: Payload to embed
        secret_key: Secret key for watermark
        strength: Watermark strength
        
    Returns:
        Watermarked audio
    """
    watermark = AudioWatermark(secret_key=secret_key, strength=strength)
    return watermark.embed(audio, payload)


def detect_watermark(
    audio: np.ndarray,
    secret_key: str = "bangla_voice_clone"
) -> Tuple[str, float]:
    """
    Detect watermark in audio.
    
    Args:
        audio: Potentially watermarked audio
        secret_key: Secret key used for watermarking
        
    Returns:
        Tuple of (payload, confidence)
    """
    watermark = AudioWatermark(secret_key=secret_key)
    return watermark.detect(audio)


def create_watermark_payload(
    user_id: str,
    voice_id: str,
    timestamp: int | None = None
) -> str:
    """
    Create a standard watermark payload.
    
    Args:
        user_id: User identifier
        voice_id: Voice identifier
        timestamp: Unix timestamp (current time if not provided)
        
    Returns:
        Formatted payload string
    """
    import time
    
    if timestamp is None:
        timestamp = int(time.time())
    
    # Create compact payload (max 32 bytes)
    # Format: USER:VOICE:TS
    user_short = user_id[:8] if len(user_id) > 8 else user_id
    voice_short = voice_id[:8] if len(voice_id) > 8 else voice_id
    ts_hex = format(timestamp, "x")[-8:]  # Last 8 hex chars of timestamp
    
    payload = f"{user_short}:{voice_short}:{ts_hex}"
    
    return payload[:32]  # Ensure max length
