"""
Synthesis Routes.
"""

import base64
import io
import tempfile
from pathlib import Path
from typing import Annotated

import numpy as np
from fastapi import APIRouter, File, Form, HTTPException, Query, UploadFile, status
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from ..dependencies import (
    CurrentUserDep,
    SynthesizerDep,
    VoiceClonerDep,
    VoiceStoreDep,
    UserManagerDep,
    BatchProcessorDep,
)


router = APIRouter()


# Request/Response Models

class SynthesisRequest(BaseModel):
    """Request for text-to-speech synthesis."""
    text: str = Field(..., min_length=1, max_length=5000, description="Bangla text to synthesize")
    voice_id: str = Field(..., description="Voice ID to use")
    speed: float = Field(1.0, ge=0.5, le=2.0, description="Speech speed multiplier")
    add_watermark: bool = Field(True, description="Add audio watermark")
    output_format: str = Field("wav", description="Output audio format (wav, mp3)")


class SynthesisResponse(BaseModel):
    """Response for synthesis (metadata only)."""
    success: bool
    duration_seconds: float
    sample_rate: int
    audio_base64: str | None = None


class BatchSynthesisRequest(BaseModel):
    """Request for batch synthesis."""
    texts: list[str] = Field(..., min_items=1, max_items=100, description="List of texts to synthesize")
    voice_id: str = Field(..., description="Voice ID to use")
    speed: float = Field(1.0, ge=0.5, le=2.0)


class BatchSynthesisItem(BaseModel):
    """Individual item in batch response."""
    index: int
    success: bool
    duration_seconds: float | None
    error: str | None = None
    audio_base64: str | None = None


class BatchSynthesisResponse(BaseModel):
    """Response for batch synthesis."""
    total: int
    successful: int
    failed: int
    results: list[BatchSynthesisItem]


class QuickCloneRequest(BaseModel):
    """Request for quick clone (one-shot cloning)."""
    text: str = Field(..., min_length=1, max_length=5000)


# Routes

@router.post("/speak", response_class=StreamingResponse)
async def synthesize_speech(
    request: SynthesisRequest,
    current_user: CurrentUserDep,
    synthesizer: SynthesizerDep,
    voice_store: VoiceStoreDep,
    user_manager: UserManagerDep
):
    """
    Synthesize speech from Bangla text.
    
    Returns audio directly as a streaming response.
    
    **Example:**
    ```
    POST /synthesis/speak
    {
        "text": "আমি বাংলায় কথা বলি।",
        "voice_id": "voice_123",
        "speed": 1.0
    }
    ```
    """
    # Check quota
    if not user_manager.check_quota(current_user.user_id, "synthesis"):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Synthesis quota exceeded for today"
        )
    
    # Check voice exists
    if not voice_store.exists(request.voice_id):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Voice not found: {request.voice_id}"
        )
    
    # Get embedding
    embedding = voice_store.get_embedding(request.voice_id)
    
    # Synthesize
    try:
        audio = synthesizer.synthesize(
            text=request.text,
            speaker_embedding=embedding,
            speed=request.speed,
            add_watermark=request.add_watermark
        )
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Synthesis failed: {str(e)}"
        )
    
    # Increment usage
    user_manager.increment_usage(current_user.user_id, "synthesis")
    
    # Convert to audio format
    import soundfile as sf
    
    buffer = io.BytesIO()
    sf.write(buffer, audio, 24000, format="WAV")
    buffer.seek(0)
    
    return StreamingResponse(
        buffer,
        media_type="audio/wav",
        headers={
            "Content-Disposition": f"attachment; filename=synthesis.wav"
        }
    )


@router.post("/speak/json", response_model=SynthesisResponse)
async def synthesize_speech_json(
    request: SynthesisRequest,
    current_user: CurrentUserDep,
    synthesizer: SynthesizerDep,
    voice_store: VoiceStoreDep,
    user_manager: UserManagerDep
):
    """
    Synthesize speech and return as JSON with base64 audio.
    
    Useful for clients that prefer JSON responses.
    """
    # Check quota
    if not user_manager.check_quota(current_user.user_id, "synthesis"):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Synthesis quota exceeded for today"
        )
    
    # Check voice exists
    if not voice_store.exists(request.voice_id):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Voice not found: {request.voice_id}"
        )
    
    # Get embedding
    embedding = voice_store.get_embedding(request.voice_id)
    
    # Synthesize
    try:
        audio = synthesizer.synthesize(
            text=request.text,
            speaker_embedding=embedding,
            speed=request.speed,
            add_watermark=request.add_watermark
        )
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Synthesis failed: {str(e)}"
        )
    
    # Increment usage
    user_manager.increment_usage(current_user.user_id, "synthesis")
    
    # Convert to base64
    import soundfile as sf
    
    buffer = io.BytesIO()
    sf.write(buffer, audio, 24000, format="WAV")
    audio_base64 = base64.b64encode(buffer.getvalue()).decode()
    
    return SynthesisResponse(
        success=True,
        duration_seconds=len(audio) / 24000,
        sample_rate=24000,
        audio_base64=audio_base64
    )


@router.post("/batch", response_model=BatchSynthesisResponse)
async def batch_synthesize(
    request: BatchSynthesisRequest,
    current_user: CurrentUserDep,
    batch_processor: BatchProcessorDep,
    voice_store: VoiceStoreDep,
    user_manager: UserManagerDep
):
    """
    Batch synthesize multiple texts.
    
    Efficient for processing many texts at once.
    Maximum 100 texts per request.
    """
    # Check quota
    remaining_quota = (
        current_user.quotas.get("max_synthesis_per_day", 1000) -
        current_user.usage.get("synthesis_count_today", 0)
    )
    
    if len(request.texts) > remaining_quota:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=f"Batch size exceeds daily quota. Remaining: {remaining_quota}"
        )
    
    # Check voice exists
    if not voice_store.exists(request.voice_id):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Voice not found: {request.voice_id}"
        )
    
    # Get embedding
    embedding = voice_store.get_embedding(request.voice_id)
    
    # Create batch requests
    from ...inference import SynthesisRequest as BatchRequest
    
    batch_requests = [
        BatchRequest(
            request_id=f"batch_{i}",
            text=text,
            speaker_embedding=embedding
        )
        for i, text in enumerate(request.texts)
    ]
    
    # Process batch
    results = batch_processor.process_batch(batch_requests)
    
    # Format response
    response_items = []
    successful = 0
    failed = 0
    
    for i, result in enumerate(results):
        if result.success:
            successful += 1
            import soundfile as sf
            buffer = io.BytesIO()
            sf.write(buffer, result.audio, result.sample_rate, format="WAV")
            audio_base64 = base64.b64encode(buffer.getvalue()).decode()
            
            response_items.append(BatchSynthesisItem(
                index=i,
                success=True,
                duration_seconds=len(result.audio) / result.sample_rate,
                audio_base64=audio_base64
            ))
        else:
            failed += 1
            response_items.append(BatchSynthesisItem(
                index=i,
                success=False,
                duration_seconds=None,
                error=result.error
            ))
    
    # Increment usage
    user_manager.increment_usage(current_user.user_id, "synthesis", successful)
    
    return BatchSynthesisResponse(
        total=len(request.texts),
        successful=successful,
        failed=failed,
        results=response_items
    )


@router.post("/quick-clone", response_class=StreamingResponse)
async def quick_clone(
    current_user: CurrentUserDep,
    voice_cloner: VoiceClonerDep,
    user_manager: UserManagerDep,
    audio_file: UploadFile = File(..., description="Voice sample for cloning"),
    text: str = Form(..., description="Text to synthesize")
):
    """
    One-shot voice cloning.
    
    Upload a voice sample and immediately synthesize text in that voice.
    The voice is not saved for future use.
    
    **Note:** For better quality, use `/voices/register` and then `/synthesis/speak`.
    """
    # Check quota
    if not user_manager.check_quota(current_user.user_id, "synthesis"):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Synthesis quota exceeded for today"
        )
    
    # Save temp file
    suffix = Path(audio_file.filename or ".wav").suffix
    temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    content = await audio_file.read()
    temp_file.write(content)
    temp_file.close()
    
    try:
        # Clone and synthesize
        audio = voice_cloner.clone_and_speak(
            text=text,
            voice_samples=[temp_file.name]
        )
        
        # Increment usage
        user_manager.increment_usage(current_user.user_id, "synthesis")
        
        # Return audio
        import soundfile as sf
        
        buffer = io.BytesIO()
        sf.write(buffer, audio, 24000, format="WAV")
        buffer.seek(0)
        
        return StreamingResponse(
            buffer,
            media_type="audio/wav",
            headers={
                "Content-Disposition": f"attachment; filename=quick_clone.wav"
            }
        )
    finally:
        import os
        os.unlink(temp_file.name)


@router.post("/stream")
async def stream_synthesis(
    request: SynthesisRequest,
    current_user: CurrentUserDep,
    synthesizer: SynthesizerDep,
    voice_store: VoiceStoreDep,
    user_manager: UserManagerDep
):
    """
    Stream synthesis for long text.
    
    Returns audio chunks as they are generated.
    Useful for long texts where immediate feedback is desired.
    """
    # Check quota
    if not user_manager.check_quota(current_user.user_id, "synthesis"):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Synthesis quota exceeded for today"
        )
    
    # Check voice exists
    if not voice_store.exists(request.voice_id):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Voice not found: {request.voice_id}"
        )
    
    # Get embedding
    embedding = voice_store.get_embedding(request.voice_id)
    
    async def generate():
        """Generate audio chunks."""
        import soundfile as sf
        
        for audio_chunk in synthesizer.synthesize_streaming(
            text=request.text,
            speaker_embedding=embedding
        ):
            buffer = io.BytesIO()
            sf.write(buffer, audio_chunk, 24000, format="WAV")
            yield buffer.getvalue()
        
        # Increment usage after completion
        user_manager.increment_usage(current_user.user_id, "synthesis")
    
    return StreamingResponse(
        generate(),
        media_type="audio/wav"
    )
