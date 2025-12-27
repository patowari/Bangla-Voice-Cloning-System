"""
Tests for Voice Storage.
"""

import numpy as np
import pytest
from pathlib import Path

from src.storage import VoiceStore, VoiceMetadata


class TestVoiceStore:
    """Test cases for VoiceStore."""

    @pytest.fixture
    def voice_store(self, tmp_path):
        """Create voice store instance with temp directory."""
        return VoiceStore(tmp_path / "voices")

    @pytest.fixture
    def sample_embedding(self):
        """Create sample speaker embedding."""
        return np.random.randn(192).astype(np.float32)

    @pytest.fixture
    def sample_metadata(self):
        """Create sample metadata."""
        return VoiceMetadata(
            voice_id="test_voice_123",
            name="Test Voice",
            owner_id="user_456",
            sample_count=3,
            consent_verified=True
        )

    def test_save_voice(self, voice_store, sample_embedding, sample_metadata):
        """Test saving a voice."""
        voice_store.save_voice(
            voice_id=sample_metadata.voice_id,
            embedding=sample_embedding,
            metadata=sample_metadata
        )
        
        assert voice_store.exists(sample_metadata.voice_id)

    def test_load_voice(self, voice_store, sample_embedding, sample_metadata):
        """Test loading a voice."""
        # Save first
        voice_store.save_voice(
            voice_id=sample_metadata.voice_id,
            embedding=sample_embedding,
            metadata=sample_metadata
        )
        
        # Load
        embedding, metadata = voice_store.load_voice(sample_metadata.voice_id)
        
        assert np.allclose(embedding, sample_embedding)
        assert metadata.name == sample_metadata.name

    def test_load_nonexistent_voice(self, voice_store):
        """Test loading non-existent voice."""
        with pytest.raises(FileNotFoundError):
            voice_store.load_voice("nonexistent_voice")

    def test_delete_voice(self, voice_store, sample_embedding, sample_metadata):
        """Test deleting a voice."""
        # Save first
        voice_store.save_voice(
            voice_id=sample_metadata.voice_id,
            embedding=sample_embedding,
            metadata=sample_metadata
        )
        
        # Delete
        result = voice_store.delete_voice(sample_metadata.voice_id)
        
        assert result is True
        assert not voice_store.exists(sample_metadata.voice_id)

    def test_list_voices(self, voice_store, sample_embedding):
        """Test listing voices."""
        # Save multiple voices
        for i in range(3):
            voice_store.save_voice(
                voice_id=f"voice_{i}",
                embedding=sample_embedding,
                metadata=VoiceMetadata(voice_id=f"voice_{i}", name=f"Voice {i}")
            )
        
        voices = voice_store.list_voices()
        
        assert len(voices) == 3

    def test_update_metadata(self, voice_store, sample_embedding, sample_metadata):
        """Test updating metadata."""
        # Save first
        voice_store.save_voice(
            voice_id=sample_metadata.voice_id,
            embedding=sample_embedding,
            metadata=sample_metadata
        )
        
        # Update
        updated = voice_store.update_metadata(
            sample_metadata.voice_id,
            name="Updated Name",
            description="New description"
        )
        
        assert updated.name == "Updated Name"
        assert updated.description == "New description"

    def test_search_by_name(self, voice_store, sample_embedding):
        """Test searching by name."""
        # Save voices with different names
        for name in ["Test Voice", "Another Voice", "Test Sample"]:
            voice_store.save_voice(
                voice_id=name.lower().replace(" ", "_"),
                embedding=sample_embedding,
                metadata=VoiceMetadata(
                    voice_id=name.lower().replace(" ", "_"),
                    name=name
                )
            )
        
        # Search
        results = voice_store.search_by_name("Test")
        
        assert len(results) == 2

    def test_get_similar_voices(self, voice_store, sample_embedding):
        """Test finding similar voices."""
        # Save some voices
        for i in range(5):
            emb = sample_embedding + 0.1 * i * np.random.randn(192).astype(np.float32)
            voice_store.save_voice(
                voice_id=f"voice_{i}",
                embedding=emb,
                metadata=VoiceMetadata(voice_id=f"voice_{i}", name=f"Voice {i}")
            )
        
        # Find similar
        query_embedding = sample_embedding
        similar = voice_store.get_similar_voices(query_embedding, top_k=3)
        
        assert len(similar) <= 3
        # Results should be sorted by similarity
        if len(similar) > 1:
            assert similar[0][1] >= similar[1][1]


class TestVoiceMetadata:
    """Test VoiceMetadata dataclass."""

    def test_to_dict(self):
        """Test conversion to dictionary."""
        metadata = VoiceMetadata(
            voice_id="test",
            name="Test Voice",
            tags=["bangla", "male"]
        )
        
        d = metadata.to_dict()
        
        assert d["voice_id"] == "test"
        assert d["name"] == "Test Voice"
        assert d["tags"] == ["bangla", "male"]

    def test_from_dict(self):
        """Test creation from dictionary."""
        d = {
            "voice_id": "test",
            "name": "Test Voice",
            "owner_id": "user_123"
        }
        
        metadata = VoiceMetadata.from_dict(d)
        
        assert metadata.voice_id == "test"
        assert metadata.name == "Test Voice"
        assert metadata.owner_id == "user_123"


class TestVoiceStoreExportImport:
    """Test export/import functionality."""

    @pytest.fixture
    def voice_store(self, tmp_path):
        return VoiceStore(tmp_path / "voices")

    @pytest.fixture
    def sample_embedding(self):
        return np.random.randn(192).astype(np.float32)

    def test_export_voice(self, voice_store, sample_embedding, tmp_path):
        """Test exporting a voice."""
        voice_id = "export_test"
        voice_store.save_voice(
            voice_id=voice_id,
            embedding=sample_embedding,
            metadata=VoiceMetadata(voice_id=voice_id, name="Export Test")
        )
        
        export_path = tmp_path / "export.zip"
        voice_store.export_voice(voice_id, export_path)
        
        assert export_path.exists()

    def test_import_voice(self, voice_store, sample_embedding, tmp_path):
        """Test importing a voice."""
        # First export
        voice_id = "import_test"
        voice_store.save_voice(
            voice_id=voice_id,
            embedding=sample_embedding,
            metadata=VoiceMetadata(voice_id=voice_id, name="Import Test")
        )
        
        export_path = tmp_path / "export.zip"
        voice_store.export_voice(voice_id, export_path)
        
        # Delete original
        voice_store.delete_voice(voice_id)
        
        # Import
        new_id = voice_store.import_voice(export_path)
        
        assert voice_store.exists(new_id)
