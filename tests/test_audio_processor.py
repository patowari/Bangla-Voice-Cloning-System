"""
Tests for Audio Processing.
"""

import numpy as np
import pytest
from pathlib import Path

from src.preprocessing import AudioProcessor


class TestAudioProcessor:
    """Test cases for AudioProcessor."""

    @pytest.fixture
    def processor(self):
        """Create processor instance."""
        return AudioProcessor()

    @pytest.fixture
    def sample_audio(self):
        """Create sample audio data."""
        # Generate 1 second of sine wave at 440Hz
        sr = 24000
        t = np.linspace(0, 1, sr)
        audio = 0.5 * np.sin(2 * np.pi * 440 * t)
        return audio.astype(np.float32), sr

    def test_resample(self, processor, sample_audio):
        """Test audio resampling."""
        audio, sr = sample_audio
        
        # Resample to 16kHz
        resampled = processor.resample(audio, sr, 16000)
        
        expected_length = int(len(audio) * 16000 / sr)
        assert len(resampled) == pytest.approx(expected_length, rel=0.1)

    def test_normalize_loudness(self, processor, sample_audio):
        """Test loudness normalization."""
        audio, sr = sample_audio
        
        normalized = processor.normalize_loudness(audio, sr)
        
        assert isinstance(normalized, np.ndarray)
        assert len(normalized) == len(audio)

    def test_trim_silence(self, processor, sample_audio):
        """Test silence trimming."""
        audio, sr = sample_audio
        
        # Add silence at beginning and end
        silence = np.zeros(sr // 2)  # 0.5 seconds
        audio_with_silence = np.concatenate([silence, audio, silence])
        
        trimmed = processor.trim_silence(audio_with_silence, sr)
        
        # Should be shorter after trimming
        assert len(trimmed) <= len(audio_with_silence)

    def test_denoise(self, processor, sample_audio):
        """Test noise reduction."""
        audio, sr = sample_audio
        
        # Add some noise
        noise = 0.1 * np.random.randn(len(audio))
        noisy_audio = audio + noise.astype(np.float32)
        
        denoised = processor.denoise(noisy_audio, sr)
        
        assert isinstance(denoised, np.ndarray)
        assert len(denoised) == len(audio)

    def test_chunk_audio(self, processor, sample_audio):
        """Test audio chunking."""
        audio, sr = sample_audio
        
        # Create 5 seconds of audio
        long_audio = np.tile(audio, 5)
        
        # Chunk into 2 second segments
        chunks = processor.chunk_audio(long_audio, max_duration=2.0, sample_rate=sr)
        
        assert len(chunks) >= 2
        for chunk in chunks:
            assert len(chunk) <= 2 * sr

    def test_process_pipeline(self, processor, sample_audio):
        """Test full processing pipeline."""
        audio, sr = sample_audio
        
        processed = processor.process_audio(audio, sr)
        
        assert isinstance(processed, np.ndarray)


class TestAudioProcessorIO:
    """Test audio I/O operations."""

    @pytest.fixture
    def processor(self):
        return AudioProcessor()

    @pytest.fixture
    def temp_audio_file(self, tmp_path, processor):
        """Create temporary audio file."""
        audio = 0.5 * np.sin(2 * np.pi * 440 * np.linspace(0, 1, 24000))
        audio = audio.astype(np.float32)
        
        path = tmp_path / "test.wav"
        processor.save_audio(audio, path, 24000)
        
        return path

    def test_load_audio(self, processor, temp_audio_file):
        """Test loading audio file."""
        audio, sr = processor.load_audio(temp_audio_file)
        
        assert isinstance(audio, np.ndarray)
        assert sr > 0
        assert len(audio) > 0

    def test_save_audio(self, processor, tmp_path):
        """Test saving audio file."""
        audio = np.random.randn(24000).astype(np.float32)
        path = tmp_path / "output.wav"
        
        processor.save_audio(audio, path, 24000)
        
        assert path.exists()
        
        # Load and verify
        loaded, sr = processor.load_audio(path)
        assert len(loaded) == len(audio)


class TestAudioValidation:
    """Test audio validation."""

    @pytest.fixture
    def processor(self):
        return AudioProcessor()

    def test_validate_duration(self, processor):
        """Test duration validation."""
        # 5 seconds at 24kHz
        audio = np.random.randn(5 * 24000).astype(np.float32)
        
        is_valid = processor.validate_audio(audio, 24000, min_duration=1, max_duration=10)
        assert is_valid

    def test_validate_short_audio(self, processor):
        """Test rejection of too-short audio."""
        # 0.5 seconds
        audio = np.random.randn(12000).astype(np.float32)
        
        is_valid = processor.validate_audio(audio, 24000, min_duration=1, max_duration=10)
        assert not is_valid

    def test_validate_clipping(self, processor):
        """Test clipping detection."""
        # Create clipped audio
        audio = np.ones(24000).astype(np.float32) * 2  # Beyond [-1, 1]
        
        # Should detect clipping
        has_clipping = processor.detect_clipping(audio)
        assert has_clipping
