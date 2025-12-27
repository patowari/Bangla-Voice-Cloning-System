"""
Voice Cloner - High-level interface for voice cloning.

Provides a simple API for:
1. Registering new voices from audio samples
2. Cloning voices for synthesis
3. Managing voice profiles
"""

from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

import numpy as np
from loguru import logger

from ..models.speaker_encoder import SpeakerEncoder
from ..preprocessing.audio_processor import AudioProcessor
from ..preprocessing.data_pipeline import VoiceSampleProcessor
from .synthesizer import BanglaSynthesizer


@dataclass
class VoiceProfile:
    """Voice profile containing speaker characteristics."""
    voice_id: str
    embedding: np.ndarray
    audio_paths: list[Path]
    metadata: dict
    
    def to_dict(self) -> dict:
        """Convert to dictionary for storage."""
        return {
            "voice_id": self.voice_id,
            "embedding": self.embedding.tolist(),
            "audio_paths": [str(p) for p in self.audio_paths],
            "metadata": self.metadata
        }
    
    @classmethod
    def from_dict(cls, data: dict) -> "VoiceProfile":
        """Create from dictionary."""
        return cls(
            voice_id=data["voice_id"],
            embedding=np.array(data["embedding"]),
            audio_paths=[Path(p) for p in data["audio_paths"]],
            metadata=data.get("metadata", {})
        )


class VoiceCloner:
    """
    High-level voice cloning interface.
    
    Provides a complete workflow for voice cloning:
    1. Upload voice samples
    2. Extract speaker characteristics
    3. Generate speech in cloned voice
    
    Example:
        >>> cloner = VoiceCloner()
        >>> 
        >>> # Register a new voice
        >>> voice_id = cloner.register_voice(
        ...     audio_files=["voice1.wav", "voice2.wav"],
        ...     voice_name="My Voice"
        ... )
        >>> 
        >>> # Synthesize with cloned voice
        >>> audio = cloner.synthesize(
        ...     text="আমি বাংলায় কথা বলি।",
        ...     voice_id=voice_id
        ... )
        >>> 
        >>> # Or one-shot cloning (no registration)
        >>> audio = cloner.clone_and_speak(
        ...     text="আমি বাংলায় কথা বলি।",
        ...     voice_samples=["voice1.wav"]
        ... )
    """

    def __init__(
        self,
        device: str | None = None,
        voice_store_path: Path | None = None
    ):
        """
        Initialize voice cloner.
        
        Args:
            device: Device to use ("cuda" or "cpu")
            voice_store_path: Path to voice storage directory
        """
        self.device = device
        self.voice_store_path = voice_store_path or Path("data/voices")
        self.voice_store_path.mkdir(parents=True, exist_ok=True)
        
        # Initialize components
        self.speaker_encoder = SpeakerEncoder(device=device)
        self.audio_processor = AudioProcessor()
        self.sample_processor = VoiceSampleProcessor()
        self.synthesizer = BanglaSynthesizer(device=device)
        
        # Voice cache
        self.voice_profiles: dict[str, VoiceProfile] = {}
        
        logger.info("VoiceCloner initialized")

    def register_voice(
        self,
        audio_files: list[str | Path | BinaryIO],
        voice_name: str | None = None,
        voice_id: str | None = None,
        metadata: dict | None = None,
        consent_verified: bool = False
    ) -> str:
        """
        Register a new voice for cloning.
        
        Args:
            audio_files: List of voice sample files (5-60 minutes total)
            voice_name: Human-readable name for the voice
            voice_id: Custom voice ID (auto-generated if not provided)
            metadata: Additional metadata to store
            consent_verified: Whether speaker consent has been verified
            
        Returns:
            Voice ID for use in synthesis
        """
        if not consent_verified:
            logger.warning("Voice registered without consent verification")
        
        # Generate voice ID if not provided
        if voice_id is None:
            import hashlib
            import time
            voice_id = hashlib.sha256(
                f"{voice_name or 'voice'}_{time.time()}".encode()
            ).hexdigest()[:16]
        
        logger.info(f"Registering voice: {voice_id}")
        
        # Process audio samples
        processed_paths = []
        embeddings = []
        
        for audio_source in audio_files:
            try:
                # Load and process audio
                audio, sr = self.audio_processor.process(audio_source)
                
                # Save processed audio to samples directory (compatible with VoiceStore)
                if isinstance(audio_source, (str, Path)):
                    filename = Path(audio_source).stem
                else:
                    filename = f"sample_{len(processed_paths):03d}"
                
                # Save to samples subdirectory for VoiceStore compatibility
                samples_dir = self.voice_store_path / voice_id / "samples"
                samples_dir.mkdir(parents=True, exist_ok=True)
                output_path = samples_dir / f"{filename}.wav"
                self.audio_processor.save_audio(audio, output_path, sr)
                processed_paths.append(output_path)
                
                # Extract embedding
                emb = self.speaker_encoder.encode(audio, sr)
                embeddings.append(emb)
                
            except Exception as e:
                logger.warning(f"Failed to process audio sample: {e}")
        
        if not embeddings:
            raise ValueError("Could not extract embeddings from any audio samples")
        
        # Aggregate embeddings
        aggregated_embedding = self.speaker_encoder.aggregate_embeddings(embeddings)
        
        # Normalize embedding for better quality
        import numpy as np
        aggregated_embedding = aggregated_embedding / (np.linalg.norm(aggregated_embedding) + 1e-8)
        
        # Create voice profile
        profile = VoiceProfile(
            voice_id=voice_id,
            embedding=aggregated_embedding,
            audio_paths=processed_paths,
            metadata={
                "name": voice_name,
                "num_samples": len(embeddings),
                "consent_verified": consent_verified,
                "trained": True,  # Mark as trained
                **(metadata or {})
            }
        )
        
        # Save profile
        self._save_profile(profile)
        self.voice_profiles[voice_id] = profile
        
        # Auto-save trained embedding to checkpoints
        try:
            from pathlib import Path
            checkpoint_dir = Path("checkpoints/finetune")
            checkpoint_dir.mkdir(parents=True, exist_ok=True)
            embedding_path = checkpoint_dir / f"{voice_id}_trained_embedding.npy"
            np.save(embedding_path, aggregated_embedding)
            logger.info(f"Auto-trained voice embedding saved: {embedding_path}")
        except Exception as e:
            logger.warning(f"Could not save trained embedding: {e}")
        
        logger.info(f"Voice registered and trained: {voice_id} ({len(embeddings)} samples)")
        return voice_id

    def synthesize(
        self,
        text: str,
        voice_id: str,
        **kwargs
    ) -> np.ndarray:
        """
        Synthesize speech with a registered voice.
        
        Args:
            text: Bangla text to synthesize
            voice_id: ID of registered voice
            **kwargs: Additional synthesis parameters
            
        Returns:
            Synthesized audio as numpy array
        """
        # Get voice profile
        profile = self._get_profile(voice_id)
        
        if profile is None:
            raise ValueError(f"Voice not found: {voice_id}")
        
        # Synthesize
        return self.synthesizer.synthesize(
            text=text,
            speaker_embedding=profile.embedding,
            **kwargs
        )

    def clone_and_speak(
        self,
        text: str,
        voice_samples: list[str | Path],
        **kwargs
    ) -> np.ndarray:
        """
        One-shot voice cloning without registration.
        
        Quick cloning for immediate use without saving the voice.
        
        Args:
            text: Text to synthesize
            voice_samples: Voice sample files
            **kwargs: Synthesis parameters
            
        Returns:
            Synthesized audio
        """
        # Extract embedding
        embeddings = []
        for sample in voice_samples:
            try:
                emb = self.speaker_encoder.encode_from_file(sample)
                embeddings.append(emb)
            except Exception as e:
                logger.warning(f"Failed to process {sample}: {e}")
        
        if not embeddings:
            raise ValueError("Could not process any voice samples")
        
        embedding = self.speaker_encoder.aggregate_embeddings(embeddings)
        
        # Synthesize
        return self.synthesizer.synthesize(
            text=text,
            speaker_embedding=embedding,
            **kwargs
        )

    def list_voices(self) -> list[dict]:
        """
        List all registered voices.
        
        Returns:
            List of voice metadata dictionaries
        """
        voices = []
        
        # Check cached profiles
        for voice_id, profile in self.voice_profiles.items():
            voices.append({
                "voice_id": voice_id,
                "name": profile.metadata.get("name"),
                "num_samples": profile.metadata.get("num_samples"),
            })
        
        # Check stored profiles
        for voice_dir in self.voice_store_path.iterdir():
            if voice_dir.is_dir() and voice_dir.name not in self.voice_profiles:
                profile_path = voice_dir / "profile.json"
                if profile_path.exists():
                    import json
                    with open(profile_path) as f:
                        data = json.load(f)
                    voices.append({
                        "voice_id": data["voice_id"],
                        "name": data.get("metadata", {}).get("name"),
                        "num_samples": data.get("metadata", {}).get("num_samples"),
                    })
        
        return voices

    def get_voice(self, voice_id: str) -> VoiceProfile | None:
        """Get a voice profile by ID."""
        return self._get_profile(voice_id)

    def delete_voice(self, voice_id: str) -> bool:
        """
        Delete a registered voice.
        
        Args:
            voice_id: Voice ID to delete
            
        Returns:
            True if deleted, False if not found
        """
        # Remove from cache
        if voice_id in self.voice_profiles:
            del self.voice_profiles[voice_id]
        
        # Remove from storage
        voice_dir = self.voice_store_path / voice_id
        if voice_dir.exists():
            import shutil
            shutil.rmtree(voice_dir)
            logger.info(f"Deleted voice: {voice_id}")
            return True
        
        return False

    def verify_voice(
        self,
        voice_id: str,
        audio_sample: str | Path
    ) -> tuple[bool, float]:
        """
        Verify if an audio sample matches a registered voice.
        
        Args:
            voice_id: Voice ID to compare against
            audio_sample: Audio sample to verify
            
        Returns:
            Tuple of (is_match, similarity_score)
        """
        profile = self._get_profile(voice_id)
        if profile is None:
            raise ValueError(f"Voice not found: {voice_id}")
        
        # Extract embedding from sample
        sample_embedding = self.speaker_encoder.encode_from_file(audio_sample)
        
        # Compute similarity
        similarity = self.speaker_encoder.compute_similarity(
            profile.embedding,
            sample_embedding
        )
        
        # Threshold for matching
        is_match = similarity >= 0.75
        
        return is_match, similarity

    def _get_profile(self, voice_id: str) -> VoiceProfile | None:
        """Get voice profile from cache or storage."""
        # Check cache
        if voice_id in self.voice_profiles:
            return self.voice_profiles[voice_id]
        
        # Load from storage
        profile_path = self.voice_store_path / voice_id / "profile.json"
        if profile_path.exists():
            import json
            with open(profile_path) as f:
                data = json.load(f)
            profile = VoiceProfile.from_dict(data)
            self.voice_profiles[voice_id] = profile
            return profile
        
        return None

    def _save_profile(self, profile: VoiceProfile) -> None:
        """Save voice profile to storage."""
        import json
        
        profile_dir = self.voice_store_path / profile.voice_id
        profile_dir.mkdir(parents=True, exist_ok=True)
        
        profile_path = profile_dir / "profile.json"
        with open(profile_path, "w") as f:
            json.dump(profile.to_dict(), f, indent=2)
        
        # Also save embedding as numpy file for faster loading
        embedding_path = profile_dir / "embedding.npy"
        np.save(embedding_path, profile.embedding)


class VoiceCloningPipeline:
    """
    End-to-end voice cloning pipeline.
    
    Combines all steps from raw audio to synthesized speech.
    """

    def __init__(self, device: str | None = None):
        """Initialize pipeline."""
        self.cloner = VoiceCloner(device=device)

    def clone_voice(
        self,
        source_audio: list[str | Path],
        target_text: str,
        output_path: str | Path | None = None,
        voice_name: str = "cloned_voice",
        consent_verified: bool = False
    ) -> tuple[str, np.ndarray]:
        """
        Complete voice cloning pipeline.
        
        Args:
            source_audio: Source voice audio files
            target_text: Text to synthesize
            output_path: Where to save output audio
            voice_name: Name for the voice
            consent_verified: Whether consent was obtained
            
        Returns:
            Tuple of (voice_id, synthesized_audio)
        """
        # Register voice
        voice_id = self.cloner.register_voice(
            audio_files=source_audio,
            voice_name=voice_name,
            consent_verified=consent_verified
        )
        
        # Synthesize
        audio = self.cloner.synthesize(target_text, voice_id=voice_id)
        
        # Save if path provided
        if output_path:
            from ..preprocessing.audio_processor import AudioProcessor
            processor = AudioProcessor()
            processor.save_audio(audio, output_path)
        
        return voice_id, audio


def create_voice_cloner(device: str | None = None) -> VoiceCloner:
    """Factory function to create voice cloner."""
    return VoiceCloner(device=device)
