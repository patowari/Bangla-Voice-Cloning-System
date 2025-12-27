"""
Inference module for Bangla Voice Cloning.

Provides synthesis, voice cloning, and batch processing capabilities.
"""

from .batch_processor import (
    AsyncBatchProcessor,
    BatchProcessor,
    StreamingBatchProcessor,
    SynthesisQueue,
    SynthesisRequest,
    SynthesisResult,
    create_batch_processor,
)
from .synthesizer import BanglaSynthesizer
from .voice_cloner import (
    VoiceCloner,
    VoiceCloningPipeline,
    VoiceProfile,
    create_voice_cloner,
)

__all__ = [
    # Core synthesis
    "BanglaSynthesizer",
    # Voice cloning
    "VoiceCloner",
    "VoiceCloningPipeline",
    "VoiceProfile",
    "create_voice_cloner",
    # Batch processing
    "BatchProcessor",
    "AsyncBatchProcessor",
    "SynthesisQueue",
    "StreamingBatchProcessor",
    "SynthesisRequest",
    "SynthesisResult",
    "create_batch_processor",
]
