"""
Pytest fixtures for Bangla Voice Cloning tests.
"""

import numpy as np
import pytest
from pathlib import Path
import tempfile


@pytest.fixture(scope="session")
def temp_dir():
    """Create temporary directory for test files."""
    with tempfile.TemporaryDirectory() as tmpdir:
        yield Path(tmpdir)


@pytest.fixture(scope="session")
def sample_audio():
    """Generate sample audio for testing."""
    # 1 second of 440Hz sine wave at 24kHz
    sr = 24000
    duration = 1.0
    t = np.linspace(0, duration, int(sr * duration), dtype=np.float32)
    audio = 0.5 * np.sin(2 * np.pi * 440 * t)
    return audio, sr


@pytest.fixture(scope="session")
def sample_embedding():
    """Generate sample speaker embedding."""
    return np.random.randn(192).astype(np.float32)


@pytest.fixture(scope="session")
def sample_bangla_text():
    """Sample Bangla text for testing."""
    return "আমি বাংলায় কথা বলি। এটি একটি পরীক্ষা।"


@pytest.fixture(scope="session")
def sample_bangla_sentences():
    """Multiple Bangla sentences for batch testing."""
    return [
        "আমি বাংলায় কথা বলি।",
        "বাংলা আমার মাতৃভাষা।",
        "আজ আকাশে মেঘ করেছে।",
        "তুমি কেমন আছ?",
        "ধন্যবাদ আপনাকে।"
    ]


@pytest.fixture
def audio_file(temp_dir, sample_audio):
    """Create temporary audio file."""
    import soundfile as sf
    
    audio, sr = sample_audio
    path = temp_dir / "test_audio.wav"
    sf.write(str(path), audio, sr)
    
    yield path
    
    # Cleanup
    if path.exists():
        path.unlink()


@pytest.fixture(scope="session")
def mock_settings():
    """Mock settings for testing."""
    class MockSettings:
        device = "cpu"
        sample_rate = 24000
        voice_storage_path = Path("test_data/voices")
        user_storage_path = Path("test_data/users")
        environment = "test"
        debug = True
    
    return MockSettings()
