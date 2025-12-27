"""
Global configuration settings for Jago Bangla Voice Cloning System.
Uses pydantic-settings for type-safe configuration with environment variable support.
"""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """
    Application settings with sensible defaults for Bangla TTS.
    All settings can be overridden via environment variables.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ==================== Paths ====================
    base_dir: Path = Field(default=Path(__file__).parent.parent, description="Project root")
    data_dir: Path = Field(default=None, description="Data directory")
    checkpoint_dir: Path = Field(default=None, description="Model checkpoints")
    voice_store_dir: Path = Field(default=None, description="User voice embeddings")
    cache_dir: Path = Field(default=None, description="Audio cache")

    @field_validator("data_dir", "checkpoint_dir", "voice_store_dir", "cache_dir", mode="before")
    @classmethod
    def set_default_paths(cls, v, info):
        if v is None:
            base = Path(__file__).parent.parent
            defaults = {
                "data_dir": base / "data",
                "checkpoint_dir": base / "checkpoints",
                "voice_store_dir": base / "data" / "voices",
                "cache_dir": base / "data" / "audio_cache",
            }
            return defaults.get(info.field_name)
        return Path(v)

    # ==================== Audio Processing ====================
    sample_rate: int = Field(default=22050, description="Target sample rate for TTS")
    speaker_encoder_sr: int = Field(default=16000, description="Speaker encoder sample rate")
    n_fft: int = Field(default=1024, description="FFT size")
    hop_length: int = Field(default=256, description="Hop length for STFT")
    win_length: int = Field(default=1024, description="Window length for STFT")
    n_mels: int = Field(default=80, description="Number of mel filterbanks")
    mel_fmin: float = Field(default=0.0, description="Minimum frequency for mel")
    mel_fmax: float = Field(default=8000.0, description="Maximum frequency for mel")

    # Audio preprocessing
    min_audio_duration: float = Field(default=1.0, description="Minimum audio duration in seconds")
    max_audio_duration: float = Field(default=30.0, description="Maximum audio duration per chunk")
    silence_threshold_db: float = Field(default=-40.0, description="Silence threshold in dB")
    target_loudness_lufs: float = Field(default=-23.0, description="Target loudness (EBU R128)")

    # ==================== Speaker Encoder ====================
    speaker_encoder_model: Literal["ecapa", "xvector", "resemblyzer"] = Field(
        default="ecapa", description="Speaker encoder architecture"
    )
    speaker_embedding_dim: int = Field(default=192, description="Speaker embedding dimension")
    min_embedding_audio_sec: float = Field(default=3.0, description="Minimum audio for embedding")
    max_embedding_audio_sec: float = Field(default=30.0, description="Maximum audio for embedding")

    # ==================== TTS Model ====================
    tts_model: Literal["vits", "xtts", "fastspeech2"] = Field(
        default="vits", description="TTS acoustic model"
    )
    vocoder_model: Literal["hifigan", "bigvgan", "waveglow"] = Field(
        default="hifigan", description="Neural vocoder"
    )

    # VITS-specific
    vits_checkpoint: str = Field(
        default="tts_models/bn/custom/vits-bn", description="VITS model identifier"
    )
    vits_use_sdp: bool = Field(default=True, description="Use stochastic duration predictor")

    # XTTS-specific (alternative)
    xtts_checkpoint: str = Field(
        default="tts_models/multilingual/multi-dataset/xtts_v2",
        description="XTTS model identifier",
    )

    # ==================== Training ====================
    batch_size: int = Field(default=16, description="Training batch size")
    learning_rate: float = Field(default=2e-4, description="Initial learning rate")
    warmup_steps: int = Field(default=4000, description="LR warmup steps")
    max_epochs: int = Field(default=1000, description="Maximum training epochs")
    gradient_clip: float = Field(default=5.0, description="Gradient clipping value")
    mixed_precision: bool = Field(default=True, description="Use FP16 mixed precision")
    num_workers: int = Field(default=4, description="DataLoader workers")

    # Fine-tuning
    finetune_speaker_epochs: int = Field(default=50, description="Epochs for speaker adaptation")
    finetune_lr: float = Field(default=1e-5, description="Fine-tuning learning rate")
    freeze_encoder: bool = Field(default=True, description="Freeze text encoder during fine-tune")

    # ==================== Inference ====================
    max_text_length: int = Field(default=500, description="Maximum input text characters")
    inference_batch_size: int = Field(default=1, description="Inference batch size")
    use_gpu: bool = Field(default=True, description="Use GPU for inference")
    gpu_device: int = Field(default=0, description="GPU device ID")
    inference_threads: int = Field(default=4, description="CPU threads for inference")

    # Performance
    use_torch_compile: bool = Field(default=True, description="Use torch.compile optimization")
    use_flash_attention: bool = Field(default=True, description="Use Flash Attention if available")
    cache_embeddings: bool = Field(default=True, description="Cache speaker embeddings")

    # ==================== API ====================
    api_host: str = Field(default="0.0.0.0", description="API host")
    api_port: int = Field(default=8000, description="API port")
    api_workers: int = Field(default=1, description="API workers (keep 1 for GPU)")
    api_timeout: int = Field(default=120, description="Request timeout in seconds")

    # Rate limiting
    rate_limit_requests: int = Field(default=100, description="Requests per minute per user")
    max_concurrent_synthesis: int = Field(default=4, description="Max concurrent synthesis jobs")

    # ==================== Security ====================
    secret_key: str = Field(default="change-me-in-production", description="JWT secret key")
    api_key_enabled: bool = Field(default=True, description="Require API keys")
    consent_verification: bool = Field(default=True, description="Require voice consent")
    audio_watermarking: bool = Field(default=True, description="Watermark generated audio")
    watermark_strength: float = Field(default=0.01, description="Watermark strength (0-1)")

    # ==================== Bangla-Specific ====================
    bangla_phoneme_set: str = Field(
        default="ipa_bangla", description="Phoneme set: ipa_bangla, espeak_bn"
    )
    enable_english_fallback: bool = Field(
        default=True, description="Transliterate English words in Bangla text"
    )
    normalize_unicode: bool = Field(default=True, description="Normalize Bangla Unicode")
    handle_conjuncts: bool = Field(default=True, description="Decompose Bangla conjuncts")

    # ==================== Logging ====================
    log_level: str = Field(default="INFO", description="Logging level")
    log_format: str = Field(default="json", description="Log format: json, text")
    log_file: Path | None = Field(default=None, description="Log file path")

    # ==================== Database ====================
    database_url: str = Field(
        default="sqlite+aiosqlite:///./data/voices.db", description="Database URL"
    )
    redis_url: str | None = Field(default=None, description="Redis URL for caching")

    def ensure_directories(self) -> None:
        """Create all required directories."""
        for path in [self.data_dir, self.checkpoint_dir, self.voice_store_dir, self.cache_dir]:
            path.mkdir(parents=True, exist_ok=True)

    @property
    def device(self) -> str:
        """Get torch device string."""
        import torch

        if self.use_gpu and torch.cuda.is_available():
            return f"cuda:{self.gpu_device}"
        return "cpu"


@lru_cache
def get_settings() -> Settings:
    """Get cached settings instance."""
    settings = Settings()
    settings.ensure_directories()
    return settings
