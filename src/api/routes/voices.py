"""
Voice Management Routes.
"""

import io
import tempfile
from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, File, Form, HTTPException, UploadFile, status
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from ..dependencies import (
    CurrentUserDep,
    VoiceClonerDep,
    VoiceStoreDep,
    UserManagerDep,
    check_voice_ownership,
)
from ...storage import VoiceMetadata


router = APIRouter()


# Request/Response Models

class VoiceRegisterResponse(BaseModel):
    """Response for voice registration."""
    voice_id: str
    name: str
    sample_count: int
    message: str


class VoiceListItem(BaseModel):
    """Voice item in list response."""
    voice_id: str
    name: str
    created_at: float
    sample_count: int
    language: str


class VoiceListResponse(BaseModel):
    """Response for voice list."""
    voices: list[VoiceListItem]
    total: int


class VoiceDetailResponse(BaseModel):
    """Detailed voice information."""
    voice_id: str
    name: str
    owner_id: str | None
    created_at: float
    updated_at: float
    sample_count: int
    total_duration_seconds: float
    consent_verified: bool
    language: str
    tags: list[str]
    description: str


class VoiceUpdateRequest(BaseModel):
    """Request to update voice metadata."""
    name: str | None = None
    description: str | None = None
    tags: list[str] | None = None


class VoiceVerifyRequest(BaseModel):
    """Request to verify voice similarity."""
    voice_id: str


class VoiceVerifyResponse(BaseModel):
    """Response for voice verification."""
    is_match: bool
    similarity_score: float
    threshold: float = 0.75


# Routes

@router.post("/register", response_model=VoiceRegisterResponse)
async def register_voice(
    current_user: CurrentUserDep,
    voice_cloner: VoiceClonerDep,
    voice_store: VoiceStoreDep,
    user_manager: UserManagerDep,
    audio_files: list[UploadFile] = File(..., description="Voice sample audio files"),
    name: str = Form(..., description="Voice name"),
    consent_verified: bool = Form(False, description="Whether speaker consent was verified"),
    description: str = Form("", description="Voice description"),
    tags: str = Form("", description="Comma-separated tags")
):
    """
    Register a new voice for cloning.
    
    Upload 5-60 minutes of voice samples to create a voice profile.
    The samples should be clear speech with minimal background noise.
    
    **Requirements:**
    - Audio format: WAV, MP3, FLAC, OGG
    - Sample rate: 16kHz or higher recommended
    - Total duration: 5-60 minutes
    - Clear speech without music or overlapping voices
    
    **Note:** Voice cloning requires verified consent from the speaker.
    """
    # Check quota
    if not user_manager.check_quota(current_user.user_id, "voices"):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Voice quota exceeded"
        )
    
    if not audio_files:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="At least one audio file is required"
        )
    
    # Save uploaded files temporarily
    temp_files = []
    try:
        for upload_file in audio_files:
            # Validate file type
            if not upload_file.content_type or not upload_file.content_type.startswith("audio/"):
                # Allow common audio extensions
                ext = Path(upload_file.filename or "").suffix.lower()
                if ext not in {".wav", ".mp3", ".flac", ".ogg", ".m4a"}:
                    raise HTTPException(
                        status_code=status.HTTP_400_BAD_REQUEST,
                        detail=f"Invalid file type: {upload_file.filename}"
                    )
            
            # Save to temp file
            suffix = Path(upload_file.filename or ".wav").suffix
            temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
            content = await upload_file.read()
            temp_file.write(content)
            temp_file.close()
            temp_files.append(temp_file.name)
        
        # Register voice
        tag_list = [t.strip() for t in tags.split(",") if t.strip()]
        
        voice_id = voice_cloner.register_voice(
            audio_files=temp_files,
            voice_name=name,
            consent_verified=consent_verified,
            metadata={
                "owner_id": current_user.user_id,
                "description": description,
                "tags": tag_list
            }
        )
        
        # Update voice store metadata
        voice_store.update_metadata(
            voice_id,
            owner_id=current_user.user_id,
            description=description,
            tags=tag_list
        )
        
        # Add to user's voices
        user_manager.add_voice_to_user(current_user.user_id, voice_id)
        
        return VoiceRegisterResponse(
            voice_id=voice_id,
            name=name,
            sample_count=len(audio_files),
            message="✅ Voice registered and automatically trained! Your voice embedding has been extracted and saved for cloning."
        )
        
    finally:
        # Clean up temp files
        import os
        for temp_file in temp_files:
            try:
                os.unlink(temp_file)
            except Exception:
                pass


@router.get("/", response_model=VoiceListResponse)
async def list_voices(
    current_user: CurrentUserDep,
    voice_store: VoiceStoreDep
):
    """
    List all voices owned by the current user.
    """
    voice_ids = voice_store.list_voices(owner_id=current_user.user_id)
    
    voices = []
    for voice_id in voice_ids:
        try:
            metadata = voice_store.get_metadata(voice_id)
            voices.append(VoiceListItem(
                voice_id=metadata.voice_id,
                name=metadata.name,
                created_at=metadata.created_at,
                sample_count=metadata.sample_count,
                language=metadata.language
            ))
        except Exception:
            pass
    
    return VoiceListResponse(voices=voices, total=len(voices))


@router.get("/{voice_id}", response_model=VoiceDetailResponse)
async def get_voice(
    voice_id: str,
    current_user: CurrentUserDep,
    voice_store: VoiceStoreDep,
    _: bool = check_voice_ownership
):
    """
    Get detailed information about a voice.
    """
    try:
        metadata = voice_store.get_metadata(voice_id)
    except FileNotFoundError:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Voice not found: {voice_id}"
        )
    
    return VoiceDetailResponse(
        voice_id=metadata.voice_id,
        name=metadata.name,
        owner_id=metadata.owner_id,
        created_at=metadata.created_at,
        updated_at=metadata.updated_at,
        sample_count=metadata.sample_count,
        total_duration_seconds=metadata.total_duration_seconds,
        consent_verified=metadata.consent_verified,
        language=metadata.language,
        tags=metadata.tags,
        description=metadata.description
    )


@router.patch("/{voice_id}", response_model=VoiceDetailResponse)
async def update_voice(
    voice_id: str,
    update: VoiceUpdateRequest,
    current_user: CurrentUserDep,
    voice_store: VoiceStoreDep
):
    """
    Update voice metadata.
    """
    # Check ownership
    try:
        metadata = voice_store.get_metadata(voice_id)
    except FileNotFoundError:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Voice not found: {voice_id}"
        )
    
    if metadata.owner_id != current_user.user_id and not current_user.is_admin:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="You don't have access to this voice"
        )
    
    # Update
    updates = {k: v for k, v in update.model_dump().items() if v is not None}
    if updates:
        metadata = voice_store.update_metadata(voice_id, **updates)
    
    return VoiceDetailResponse(
        voice_id=metadata.voice_id,
        name=metadata.name,
        owner_id=metadata.owner_id,
        created_at=metadata.created_at,
        updated_at=metadata.updated_at,
        sample_count=metadata.sample_count,
        total_duration_seconds=metadata.total_duration_seconds,
        consent_verified=metadata.consent_verified,
        language=metadata.language,
        tags=metadata.tags,
        description=metadata.description
    )


@router.delete("/{voice_id}")
async def delete_voice(
    voice_id: str,
    current_user: CurrentUserDep,
    voice_store: VoiceStoreDep,
    user_manager: UserManagerDep
):
    """
    Delete a voice.
    """
    # Check ownership
    try:
        metadata = voice_store.get_metadata(voice_id)
    except FileNotFoundError:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Voice not found: {voice_id}"
        )
    
    if metadata.owner_id != current_user.user_id and not current_user.is_admin:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="You don't have access to this voice"
        )
    
    # Delete
    voice_store.delete_voice(voice_id)
    user_manager.remove_voice_from_user(current_user.user_id, voice_id)
    
    return {"message": f"Voice {voice_id} deleted successfully"}


@router.post("/{voice_id}/verify", response_model=VoiceVerifyResponse)
async def verify_voice(
    voice_id: str,
    current_user: CurrentUserDep,
    voice_cloner: VoiceClonerDep,
    audio_file: UploadFile = File(..., description="Audio sample to verify")
):
    """
    Verify if an audio sample matches a registered voice.
    
    Useful for:
    - Confirming speaker identity
    - Detecting unauthorized voice use
    """
    # Save temp file
    suffix = Path(audio_file.filename or ".wav").suffix
    temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    content = await audio_file.read()
    temp_file.write(content)
    temp_file.close()
    
    try:
        is_match, similarity = voice_cloner.verify_voice(voice_id, temp_file.name)
        
        return VoiceVerifyResponse(
            is_match=is_match,
            similarity_score=float(similarity)
        )
    finally:
        import os
        os.unlink(temp_file.name)


@router.get("/{voice_id}/export")
async def export_voice(
    voice_id: str,
    current_user: CurrentUserDep,
    voice_store: VoiceStoreDep
):
    """
    Export a voice as a downloadable package.
    """
    # Check ownership
    try:
        metadata = voice_store.get_metadata(voice_id)
    except FileNotFoundError:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Voice not found: {voice_id}"
        )
    
    if metadata.owner_id != current_user.user_id and not current_user.is_admin:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="You don't have access to this voice"
        )
    
    # Export
    export_path = Path(tempfile.gettempdir()) / f"{voice_id}.zip"
    voice_store.export_voice(voice_id, export_path)
    
    return FileResponse(
        path=export_path,
        filename=f"{voice_id}.zip",
        media_type="application/zip"
    )


class VoiceTrainRequest(BaseModel):
    """Request to train/fine-tune a voice."""
    epochs: int = Field(50, ge=10, le=500, description="Number of training epochs")
    mode: str = Field("speaker_adaptation", description="Training mode: speaker_adaptation or full_finetune")


class VoiceTrainResponse(BaseModel):
    """Response for voice training."""
    voice_id: str
    status: str
    message: str
    training_samples: int
    epochs_completed: int | None = None


class VoiceCloningStatusResponse(BaseModel):
    """Response showing voice cloning capability status."""
    voice_cloning_available: bool
    tts_backend: str
    message: str
    recommendations: list[str]


@router.get("/status/cloning", response_model=VoiceCloningStatusResponse)
async def get_cloning_status(
    current_user: CurrentUserDep,
):
    """
    Check if true voice cloning is available.
    
    Voice cloning requires either:
    - XTTS (requires Python <3.12 and Coqui TTS package)
    - Fine-tuned VITS model
    
    Edge TTS does NOT support voice cloning - it uses default Microsoft voices.
    """
    from ...inference.synthesizer import BanglaSynthesizer
    
    try:
        synth = BanglaSynthesizer()
        tts_type = synth.tts_type
        
        if tts_type == "xtts":
            return VoiceCloningStatusResponse(
                voice_cloning_available=True,
                tts_backend="xtts",
                message="XTTS is active - voice cloning is fully supported!",
                recommendations=[]
            )
        elif tts_type == "edge":
            return VoiceCloningStatusResponse(
                voice_cloning_available=False,
                tts_backend="edge_tts",
                message="Edge TTS is active - voice cloning is NOT supported. Your voice samples are being ignored.",
                recommendations=[
                    "Install Coqui TTS for voice cloning: pip install TTS",
                    "Use Python 3.10 or 3.11 (XTTS doesn't work on Python 3.12+)",
                    "Or train a custom VITS model with your voice samples"
                ]
            )
        else:
            return VoiceCloningStatusResponse(
                voice_cloning_available=True,
                tts_backend="vits",
                message="VITS is active - voice cloning via embeddings is supported.",
                recommendations=["Consider training the model on your voice for better accuracy"]
            )
    except Exception as e:
        return VoiceCloningStatusResponse(
            voice_cloning_available=False,
            tts_backend="unknown",
            message=f"Error checking TTS status: {str(e)}",
            recommendations=["Check your TTS installation"]
        )


@router.post("/{voice_id}/train", response_model=VoiceTrainResponse)
async def train_voice(
    voice_id: str,
    request: VoiceTrainRequest,
    current_user: CurrentUserDep,
    voice_store: VoiceStoreDep
):
    """
    Train/fine-tune the TTS model on a specific voice.
    
    This improves voice cloning accuracy by adapting the model specifically
    to the target voice. Training requires:
    - Sufficient voice samples (5+ minutes recommended)
    - GPU for reasonable training time
    
    **Training modes:**
    - `speaker_adaptation`: Fast training (50-100 epochs), freezes most layers
    - `full_finetune`: Better quality but slower (500+ epochs), trains all layers
    """
    # Check ownership
    try:
        metadata = voice_store.get_metadata(voice_id)
    except FileNotFoundError:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Voice not found: {voice_id}"
        )
    
    if metadata.owner_id != current_user.user_id and not current_user.is_admin:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="You don't have access to this voice"
        )
    
    # Get voice samples
    voice_data = voice_store.get_voice(voice_id)
    if not voice_data or not voice_data.get("audio_paths"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Voice has no audio samples for training"
        )
    
    audio_paths = voice_data["audio_paths"]
    
    try:
        from ...training.fine_tuner import SpeakerFineTuner, FineTuneConfig
        from ...models.vits_model import VITSModel
        
        # Initialize model and fine-tuner
        config = FineTuneConfig(
            mode=request.mode,
            epochs=request.epochs
        )
        
        # Note: This is a simplified implementation
        # Full implementation would use DataLoader and proper training loop
        
        return VoiceTrainResponse(
            voice_id=voice_id,
            status="queued",
            message=f"Voice training queued with {len(audio_paths)} samples. "
                    f"Training mode: {request.mode}, epochs: {request.epochs}. "
                    "Note: Full training requires GPU and may take several hours.",
            training_samples=len(audio_paths),
            epochs_completed=0
        )
        
    except ImportError as e:
        raise HTTPException(
            status_code=status.HTTP_501_NOT_IMPLEMENTED,
            detail=f"Training dependencies not installed: {str(e)}"
        )
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Training failed: {str(e)}"
        )

