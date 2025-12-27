"""
Bangla Voice Cloning System.

A production-ready system for Bangla (Bengali) voice cloning.

Main Components:
- preprocessing: Text normalization, G2P, audio processing
- models: Speaker encoder, VITS, XTTS, HiFi-GAN vocoder
- training: Training pipeline and fine-tuning
- inference: Synthesis and voice cloning
- storage: Voice and user management
- api: REST API
- utils: Logging, watermarking

Quick Start:
    >>> from src.inference import VoiceCloner
    >>> 
    >>> cloner = VoiceCloner()
    >>> voice_id = cloner.register_voice(["sample1.wav", "sample2.wav"], "My Voice")
    >>> audio = cloner.synthesize("আমি বাংলায় কথা বলি।", voice_id)
"""

__version__ = "1.0.0"
__author__ = "Bangla Voice Clone Team"

from .preprocessing import (
    BanglaTextNormalizer,
    BanglaG2P,
    AudioProcessor,
    DataPipeline,
)
from .models import (
    SpeakerEncoder,
    VITSModel,
    XTTSWrapper,
    EdgeTTSWrapper,
    HiFiGANVocoder,
)
from .inference import (
    BanglaSynthesizer,
    VoiceCloner,
    BatchProcessor,
)
from .storage import (
    VoiceStore,
    UserManager,
)
from .utils import (
    setup_logging,
    add_watermark,
    detect_watermark,
)

__all__ = [
    # Version
    "__version__",
    # Preprocessing
    "BanglaTextNormalizer",
    "BanglaG2P",
    "AudioProcessor",
    "VoiceSampleProcessor",
    # Models
    "SpeakerEncoder",
    "VITSModel",
    "XTTSWrapper",
    "HiFiGANVocoder",
    # Inference
    "BanglaSynthesizer",
    "VoiceCloner",
    "BatchProcessor",
    # Storage
    "VoiceStore",
    "UserManager",
    # Utils
    "setup_logging",
    "add_watermark",
    "detect_watermark",
]
