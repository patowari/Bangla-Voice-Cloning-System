"""
Voice Store - Persistent storage for voice embeddings and profiles.

Provides:
1. Voice embedding storage and retrieval
2. Voice metadata management
3. Voice caching and indexing
"""

import json
import shutil
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterator

import numpy as np
from loguru import logger


@dataclass
class VoiceMetadata:
    """Metadata for a stored voice."""
    voice_id: str
    name: str
    owner_id: str | None = None
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    sample_count: int = 0
    total_duration_seconds: float = 0.0
    consent_verified: bool = False
    language: str = "bn"  # Bengali
    tags: list[str] = field(default_factory=list)
    description: str = ""
    extra: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        """Convert to dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "VoiceMetadata":
        """Create from dictionary."""
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})


class VoiceStore:
    """
    Persistent storage for voice profiles.
    
    Stores voice embeddings, audio samples, and metadata.
    Supports file-based and database backends.
    
    Example:
        >>> store = VoiceStore("data/voices")
        >>> 
        >>> # Save a voice
        >>> store.save_voice(
        ...     voice_id="voice_123",
        ...     embedding=embedding_array,
        ...     metadata=VoiceMetadata(
        ...         voice_id="voice_123",
        ...         name="My Voice",
        ...         owner_id="user_456"
        ...     )
        ... )
        >>> 
        >>> # Load a voice
        >>> embedding, metadata = store.load_voice("voice_123")
        >>> 
        >>> # List all voices
        >>> for voice_id in store.list_voices():
        ...     print(voice_id)
    """

    def __init__(
        self,
        storage_path: str | Path,
        cache_embeddings: bool = True,
        max_cache_size: int = 100
    ):
        """
        Initialize voice store.
        
        Args:
            storage_path: Root directory for voice storage
            cache_embeddings: Whether to cache embeddings in memory
            max_cache_size: Maximum number of embeddings to cache
        """
        self.storage_path = Path(storage_path)
        self.storage_path.mkdir(parents=True, exist_ok=True)
        
        self.cache_embeddings = cache_embeddings
        self.max_cache_size = max_cache_size
        
        # In-memory caches
        self._embedding_cache: dict[str, np.ndarray] = {}
        self._metadata_cache: dict[str, VoiceMetadata] = {}
        
        # Build index
        self._voice_index: set[str] = set()
        self._build_index()
        
        logger.info(f"VoiceStore initialized at {storage_path} ({len(self._voice_index)} voices)")

    def _build_index(self) -> None:
        """Build index of existing voices."""
        for voice_dir in self.storage_path.iterdir():
            if voice_dir.is_dir():
                # Accept directories with metadata.json OR any audio files
                has_metadata = (voice_dir / "metadata.json").exists()
                has_audio = any(voice_dir.glob("*.wav")) or any(voice_dir.glob("*.mp3")) or any(voice_dir.glob("*.webm"))
                if has_metadata or has_audio:
                    self._voice_index.add(voice_dir.name)

    def save_voice(
        self,
        voice_id: str,
        embedding: np.ndarray,
        metadata: VoiceMetadata | None = None,
        audio_samples: list[tuple[np.ndarray, int]] | None = None
    ) -> None:
        """
        Save a voice to storage.
        
        Args:
            voice_id: Unique voice identifier
            embedding: Speaker embedding array
            metadata: Voice metadata
            audio_samples: Optional list of (audio_array, sample_rate) tuples
        """
        voice_dir = self.storage_path / voice_id
        voice_dir.mkdir(parents=True, exist_ok=True)
        
        # Save embedding
        embedding_path = voice_dir / "embedding.npy"
        np.save(embedding_path, embedding)
        
        # Save metadata
        if metadata is None:
            metadata = VoiceMetadata(voice_id=voice_id, name=voice_id)
        metadata.updated_at = time.time()
        
        metadata_path = voice_dir / "metadata.json"
        with open(metadata_path, "w", encoding="utf-8") as f:
            json.dump(metadata.to_dict(), f, ensure_ascii=False, indent=2)
        
        # Save audio samples
        if audio_samples:
            import soundfile as sf
            samples_dir = voice_dir / "samples"
            samples_dir.mkdir(exist_ok=True)
            
            for i, (audio, sr) in enumerate(audio_samples):
                sample_path = samples_dir / f"sample_{i:03d}.wav"
                sf.write(str(sample_path), audio, sr)
        
        # Update caches
        if self.cache_embeddings:
            self._embedding_cache[voice_id] = embedding
            self._evict_cache_if_needed()
        self._metadata_cache[voice_id] = metadata
        self._voice_index.add(voice_id)
        
        logger.debug(f"Saved voice: {voice_id}")

    def load_voice(self, voice_id: str) -> tuple[np.ndarray | None, VoiceMetadata]:
        """
        Load a voice from storage.
        
        Args:
            voice_id: Voice identifier
            
        Returns:
            Tuple of (embedding, metadata). Embedding may be None if not yet extracted.
            
        Raises:
            FileNotFoundError: If voice doesn't exist
        """
        if voice_id not in self._voice_index:
            raise FileNotFoundError(f"Voice not found: {voice_id}")
        
        # Check cache
        if voice_id in self._embedding_cache and voice_id in self._metadata_cache:
            return self._embedding_cache[voice_id], self._metadata_cache[voice_id]
        
        voice_dir = self.storage_path / voice_id
        
        # Load embedding (may not exist for legacy voices)
        embedding = None
        embedding_path = voice_dir / "embedding.npy"
        if embedding_path.exists():
            embedding = np.load(embedding_path)
        
        # Load metadata (create default if not exists)
        metadata_path = voice_dir / "metadata.json"
        if metadata_path.exists():
            with open(metadata_path, "r", encoding="utf-8") as f:
                metadata = VoiceMetadata.from_dict(json.load(f))
        else:
            # Create default metadata for legacy voices
            audio_samples = self.get_audio_samples(voice_id)
            metadata = VoiceMetadata(
                voice_id=voice_id,
                name=voice_id,
                sample_count=len(audio_samples)
            )
        
        # Update cache
        if self.cache_embeddings and embedding is not None:
            self._embedding_cache[voice_id] = embedding
            self._evict_cache_if_needed()
        self._metadata_cache[voice_id] = metadata
        
        return embedding, metadata

    def get_embedding(self, voice_id: str) -> np.ndarray | None:
        """Get only the embedding for a voice. Returns None if not extracted yet."""
        if voice_id in self._embedding_cache:
            return self._embedding_cache[voice_id]
        
        embedding, _ = self.load_voice(voice_id)
        return embedding

    def get_metadata(self, voice_id: str) -> VoiceMetadata:
        """Get only the metadata for a voice."""
        if voice_id in self._metadata_cache:
            return self._metadata_cache[voice_id]
        
        _, metadata = self.load_voice(voice_id)
        return metadata

    def update_metadata(self, voice_id: str, **updates) -> VoiceMetadata:
        """
        Update voice metadata.
        
        Args:
            voice_id: Voice identifier
            **updates: Fields to update
            
        Returns:
            Updated metadata
        """
        metadata = self.get_metadata(voice_id)
        
        for key, value in updates.items():
            if hasattr(metadata, key):
                setattr(metadata, key, value)
        
        metadata.updated_at = time.time()
        
        # Save updated metadata
        metadata_path = self.storage_path / voice_id / "metadata.json"
        with open(metadata_path, "w", encoding="utf-8") as f:
            json.dump(metadata.to_dict(), f, ensure_ascii=False, indent=2)
        
        self._metadata_cache[voice_id] = metadata
        
        return metadata

    def delete_voice(self, voice_id: str) -> bool:
        """
        Delete a voice from storage.
        
        Args:
            voice_id: Voice identifier
            
        Returns:
            True if deleted, False if not found
        """
        if voice_id not in self._voice_index:
            return False
        
        voice_dir = self.storage_path / voice_id
        if voice_dir.exists():
            shutil.rmtree(voice_dir)
        
        # Clear from caches
        self._embedding_cache.pop(voice_id, None)
        self._metadata_cache.pop(voice_id, None)
        self._voice_index.discard(voice_id)
        
        logger.info(f"Deleted voice: {voice_id}")
        return True

    def exists(self, voice_id: str) -> bool:
        """Check if a voice exists."""
        return voice_id in self._voice_index

    def list_voices(self, owner_id: str | None = None) -> list[str]:
        """
        List all voice IDs.
        
        Args:
            owner_id: Optional filter by owner
            
        Returns:
            List of voice IDs
        """
        if owner_id is None:
            return list(self._voice_index)
        
        # Filter by owner
        result = []
        for voice_id in self._voice_index:
            try:
                metadata = self.get_metadata(voice_id)
                if metadata.owner_id == owner_id:
                    result.append(voice_id)
            except Exception:
                pass
        return result

    def iter_voices(self) -> Iterator[tuple[str, np.ndarray, VoiceMetadata]]:
        """
        Iterate over all voices.
        
        Yields:
            Tuple of (voice_id, embedding, metadata)
        """
        for voice_id in self._voice_index:
            try:
                embedding, metadata = self.load_voice(voice_id)
                yield voice_id, embedding, metadata
            except Exception as e:
                logger.warning(f"Failed to load voice {voice_id}: {e}")

    def search_by_name(self, query: str) -> list[VoiceMetadata]:
        """
        Search voices by name.
        
        Args:
            query: Search query (case-insensitive partial match)
            
        Returns:
            List of matching metadata
        """
        query_lower = query.lower()
        results = []
        
        for voice_id in self._voice_index:
            try:
                metadata = self.get_metadata(voice_id)
                if query_lower in metadata.name.lower():
                    results.append(metadata)
            except Exception:
                pass
        
        return results

    def search_by_tags(self, tags: list[str]) -> list[VoiceMetadata]:
        """
        Search voices by tags.
        
        Args:
            tags: Tags to search for
            
        Returns:
            List of matching metadata
        """
        tag_set = set(t.lower() for t in tags)
        results = []
        
        for voice_id in self._voice_index:
            try:
                metadata = self.get_metadata(voice_id)
                voice_tags = set(t.lower() for t in metadata.tags)
                if tag_set & voice_tags:  # Intersection
                    results.append(metadata)
            except Exception:
                pass
        
        return results

    def get_similar_voices(
        self,
        embedding: np.ndarray,
        top_k: int = 5,
        threshold: float = 0.5
    ) -> list[tuple[str, float]]:
        """
        Find similar voices by embedding.
        
        Args:
            embedding: Query embedding
            top_k: Number of results to return
            threshold: Minimum similarity threshold
            
        Returns:
            List of (voice_id, similarity) tuples
        """
        from scipy.spatial.distance import cosine
        
        results = []
        
        for voice_id in self._voice_index:
            try:
                stored_embedding = self.get_embedding(voice_id)
                similarity = 1 - cosine(embedding, stored_embedding)
                if similarity >= threshold:
                    results.append((voice_id, similarity))
            except Exception:
                pass
        
        # Sort by similarity
        results.sort(key=lambda x: -x[1])
        
        return results[:top_k]

    def get_audio_samples(self, voice_id: str) -> list[Path]:
        """Get audio sample paths for a voice."""
        voice_dir = self.storage_path / voice_id
        if not voice_dir.exists():
            return []
        
        # Check samples subdirectory first (new structure)
        samples_dir = voice_dir / "samples"
        if samples_dir.exists():
            return list(samples_dir.glob("*.wav")) + list(samples_dir.glob("*.mp3"))
        
        # Fallback: look for audio files directly in voice folder (legacy structure)
        audio_files = []
        for ext in ["*.wav", "*.mp3", "*.flac", "*.webm", "*.ogg"]:
            audio_files.extend(voice_dir.glob(ext))
        
        return audio_files

    def get_voice(self, voice_id: str) -> dict | None:
        """
        Get complete voice data including audio paths.
        
        Args:
            voice_id: Voice identifier
            
        Returns:
            Dictionary with voice data or None if not found
        """
        if voice_id not in self._voice_index:
            return None
        
        try:
            embedding, metadata = self.load_voice(voice_id)
            audio_paths = [str(p) for p in self.get_audio_samples(voice_id)]
            
            return {
                "voice_id": voice_id,
                "embedding": embedding,
                "metadata": metadata.to_dict(),
                "audio_paths": audio_paths,
            }
        except Exception as e:
            logger.error(f"Failed to get voice {voice_id}: {e}")
            return None

    def get_stats(self) -> dict:
        """Get storage statistics."""
        total_size = 0
        for path in self.storage_path.rglob("*"):
            if path.is_file():
                total_size += path.stat().st_size
        
        return {
            "total_voices": len(self._voice_index),
            "cached_embeddings": len(self._embedding_cache),
            "storage_size_mb": total_size / (1024 * 1024),
            "storage_path": str(self.storage_path)
        }

    def _evict_cache_if_needed(self) -> None:
        """Evict oldest cache entries if over limit."""
        if len(self._embedding_cache) > self.max_cache_size:
            # Remove oldest entries (simple FIFO)
            to_remove = len(self._embedding_cache) - self.max_cache_size
            keys_to_remove = list(self._embedding_cache.keys())[:to_remove]
            for key in keys_to_remove:
                del self._embedding_cache[key]

    def export_voice(self, voice_id: str, export_path: str | Path) -> Path:
        """
        Export a voice to a zip file.
        
        Args:
            voice_id: Voice to export
            export_path: Output path
            
        Returns:
            Path to exported file
        """
        import zipfile
        
        if voice_id not in self._voice_index:
            raise FileNotFoundError(f"Voice not found: {voice_id}")
        
        export_path = Path(export_path)
        voice_dir = self.storage_path / voice_id
        
        with zipfile.ZipFile(export_path, "w", zipfile.ZIP_DEFLATED) as zf:
            for file_path in voice_dir.rglob("*"):
                if file_path.is_file():
                    arcname = file_path.relative_to(voice_dir)
                    zf.write(file_path, arcname)
        
        logger.info(f"Exported voice {voice_id} to {export_path}")
        return export_path

    def import_voice(self, import_path: str | Path, voice_id: str | None = None) -> str:
        """
        Import a voice from a zip file.
        
        Args:
            import_path: Path to zip file
            voice_id: Optional new voice ID
            
        Returns:
            Voice ID of imported voice
        """
        import zipfile
        
        import_path = Path(import_path)
        
        with zipfile.ZipFile(import_path, "r") as zf:
            # Extract to temp location first
            import tempfile
            with tempfile.TemporaryDirectory() as tmpdir:
                zf.extractall(tmpdir)
                tmpdir = Path(tmpdir)
                
                # Read metadata to get voice_id
                metadata_path = tmpdir / "metadata.json"
                if metadata_path.exists():
                    with open(metadata_path) as f:
                        metadata = json.load(f)
                    original_id = metadata.get("voice_id", "imported")
                else:
                    original_id = "imported"
                
                # Use provided voice_id or generate new one
                new_id = voice_id or original_id
                if new_id in self._voice_index:
                    import uuid
                    new_id = f"{new_id}_{uuid.uuid4().hex[:8]}"
                
                # Move to storage
                target_dir = self.storage_path / new_id
                shutil.copytree(tmpdir, target_dir)
                
                # Update metadata with new ID
                if metadata_path.exists():
                    new_metadata_path = target_dir / "metadata.json"
                    with open(new_metadata_path) as f:
                        metadata = json.load(f)
                    metadata["voice_id"] = new_id
                    with open(new_metadata_path, "w") as f:
                        json.dump(metadata, f, indent=2)
                
                self._voice_index.add(new_id)
                logger.info(f"Imported voice as {new_id}")
                return new_id
